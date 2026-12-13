"""Rank-local scheduler, dispatch and optional sparse CUPTI capture for real requests."""

import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from srl.cost.graph.evidence import digest

from .compiled_worker import CompilerCaptureWorker


class WorkloadWorker(CompilerCaptureWorker):
    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        if self.parallel_config.data_parallel_size > 1:
            self.simrl_observe_groups()
        self.route_observer = None
        if os.environ.get("SIMRL_WORKLOAD_ROUTES") == "1":
            from .workload_routes import RouteHistograms

            self.route_observer = RouteHistograms(self.model_runner.get_model(), self.device)
        return result

    def simrl_workload_inventory(self, folder):
        import torch
        from vllm.distributed import get_tp_group

        from srl.cost.graph.semantic.compiler_fx import program_identity

        self.has_experts = self.simrl_save_fx(folder)
        self.simrl_observe_groups()
        device = torch.cuda.get_device_properties(torch.cuda.current_device())
        rank = torch.distributed.get_rank()
        manager = getattr(self.model_runner, "cudagraph_manager", None)
        if manager is not None and getattr(manager, "_graphs_captured", False):
            candidates = getattr(manager, "_candidates", None)
            if candidates is not None:
                policy = {
                    str(size): [
                        [desc.cg_mode.name, desc.num_tokens, desc.num_reqs, desc.uniform_token_count]
                        for desc in choices
                        if not desc.num_active_loras
                    ]
                    for (size, loras), choices in candidates.items()
                    if not loras
                }
                (Path(folder) / f"dispatch-rank{rank}.json").write_text(json.dumps(policy))

        return dict(
            rank=rank,
            members=list(get_tp_group().ranks),
            gpu=device.name,
            uuid=str(device.uuid),
            nccl=list(torch.cuda.nccl.version()),
            fx=digest(program_identity(self.compiler_graphs)),
            has_experts=self.has_experts,
        )

    def _observe_compilation(self):
        """Record actual compiler callbacks only in the independent submission pass."""
        try:
            from vllm.utils import jit_monitor
        except ImportError:
            return False
        original = getattr(jit_monitor, "_handle_jit_event", None)
        if original is None or not getattr(jit_monitor, "is_active", lambda: False)():
            return False

        def observe(**kwargs):
            if self.compile_bid is not None:
                event = {key: str(kwargs.get(key, "")) for key in ("backend", "event", "fn_name")}
                self.compile_events[self.compile_bid].append(event)
            return original(**kwargs)

        self.capture_stack.enter_context(patch.object(jit_monitor, "_handle_jit_event", observe))
        return True

    def simrl_workload_start(self, folder, sample, dispatch_filter=None, submission_probe=None):
        import torch
        import vllm.v1.worker.gpu.model_runner as runner_module
        from vllm.v1.metrics.batch_span import batch_span_timer

        from srl.cost.rollout.workload_cost import bucket, features

        runner = self.model_runner
        timer = batch_span_timer()
        execute = runner.execute_model
        dispatch = runner_module.dispatch_cg_and_sync_dp
        start, end = timer.record_start, timer.record_end
        self.work_dir = Path(folder)
        self.events = {}
        self.steps = {}
        self.route_steps = {}
        self.sample_inputs = {}
        self.active_bid = None
        self.prompt_lengths = {}
        self.anchors = set()
        self.capture_stack = ExitStack()
        self.submissions = {}
        self.submission_probe = None
        if submission_probe:
            from .submission_probe import SubmissionProbe

            self.submission_probe = SubmissionProbe(submission_probe)
            self.capture_stack.callback(self.submission_probe.close)
            self.compile_events = {}
            self.compile_bid = None
            self.jit_observer = self._observe_compilation()

        joint = self.parallel_config.data_parallel_size > 1
        original_batches = {}
        self.dummy_bid = None

        def observe_execute(scheduler_output, *args, **kwargs):
            for rid in scheduler_output.finished_req_ids:
                self.prompt_lengths.pop(rid, None)
            cached = scheduler_output.scheduled_cached_reqs
            computed = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
            for req in scheduler_output.scheduled_new_reqs:
                self.prompt_lengths[req.req_id] = (
                    len(req.prompt_token_ids) if req.prompt_token_ids is not None else len(req.prompt_embeds)
                )
                computed[req.req_id] = req.num_computed_tokens
            dummy = bool(kwargs.get("dummy_run"))
            if scheduler_output.num_scheduled_tokens:
                source_bid = scheduler_output.batch_id
                bid = len(self.steps) if joint else source_bid
                if dummy:
                    if not joint:
                        raise ValueError("Unexpected dummy forward outside a joint DP step.")
                    self.dummy_bid = bid
                else:
                    original_batches[source_bid] = bid
                if bid < 0 or bid in self.steps:
                    raise ValueError("Invalid real scheduler batch ID.")
                self.active_bid = bid
                self.steps[bid] = dict(
                    request_ids=[] if dummy else list(scheduler_output.num_scheduled_tokens),
                    layout=[
                        [int(computed[r]), self.prompt_lengths[r], int(q)]
                        for r, q in scheduler_output.num_scheduled_tokens.items()
                        if not dummy
                    ],
                )
                if joint:
                    self.steps[bid].update(dummy=dummy, local_batch_id=None if dummy else source_bid)
            try:
                result = execute(scheduler_output, *args, **kwargs)
                if dummy:
                    finish(self.dummy_bid, dummy=True)
                return result
            finally:
                self.active_bid = self.dummy_bid = None

        def observe_dispatch(*args, **kwargs):
            desc, tokens = dispatch(*args, **kwargs)
            if self.active_bid is not None:
                self.steps[self.active_bid]["dispatch"] = [desc.cg_mode.name, int(desc.num_tokens)]
                if joint:
                    step = self.steps[self.active_bid]
                    step["dp_tokens"] = tokens.tolist()
                    # Sample a complete rendezvous, including idle participants.
                    if sample or self.route_observer is not None:
                        from vllm.distributed import get_dp_group

                        from .workload_replicas import gather

                        layout = step["layout"]
                        local = (
                            step["dummy"],
                            tuple(step["dispatch"]),
                            len(layout),
                            sum(c < p for c, p, q in layout),
                            max((c + q for c, p, q in layout), default=0).bit_length(),
                        )
                        step["joint_anchor"] = gather(local, get_dp_group().cpu_group)
            return desc, tokens

        def begin(source_bid, *, dummy=False):
            bid = source_bid if dummy else original_batches[source_bid]
            step = self.steps[bid]
            mode, padded = step["dispatch"]
            layout = step["layout"]
            context = max((c + q for c, p, q in layout), default=0)
            key = (mode, padded, len(layout), sum(c < p for c, p, q in layout), context.bit_length())
            if joint:
                key = tuple(step.get("joint_anchor", ()))
            anchor = (
                (sample or self.route_observer is not None)
                and key not in self.anchors
                and (not dispatch_filter or bucket(features(step)) in dispatch_filter)
            )
            selected = bool(sample and anchor)
            step["sample"] = selected
            step_route = bool(self.route_observer and anchor)
            if step_route:
                self.anchors.add(key)
                self.route_observer.reset()
                self.route_steps[bid] = None
            if selected:
                self.anchors.add(key)
                torch.cuda.synchronize()
                self.simrl_profile_start()
            stream = torch.cuda.current_stream()
            before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            self.events[bid] = (before, after, stream)
            if selected:
                with torch.profiler.record_function(f"simrl/begin/{bid}"):
                    before.record(stream)
            else:
                before.record(stream)
            if self.submission_probe:
                self.compile_bid = bid
                self.compile_events[bid] = []
                self.submission_probe.begin()
            if not dummy:
                return start(source_bid)

        def finish(source_bid, *, dummy=False):
            bid = source_bid if dummy else original_batches[source_bid]
            if self.submission_probe:
                self.submission_probe.end()
                self.compile_bid = None
            before, after, stream = self.events[bid]
            if self.steps[bid]["sample"]:
                with torch.profiler.record_function(f"simrl/end/{bid}"):
                    after.record(stream)
                torch.cuda.synchronize()
                path = self.work_dir / f"sample-{bid}"
                path.mkdir(exist_ok=True)
                self.simrl_profile_end(path)
            else:
                after.record(stream)
            result = None if dummy else end(source_bid)
            if bid in self.route_steps or (self.has_experts and self.steps[bid]["sample"]):
                tokens = self.steps[bid]["dispatch"][1]
                buf = runner.input_buffers.input_ids[:tokens]
                actual = sum(q for _, _, q in self.steps[bid]["layout"])
                self.sample_inputs[bid] = digest(buf[:actual].tolist())
            if bid in self.route_steps:
                self.route_steps[bid] = self.route_observer.snapshot()
            if self.submission_probe:
                self.submissions[bid] = self.submission_probe.read()
            return result

        if joint:
            pre_forward = runner.kv_connector.pre_forward

            def before_forward(*args, **kwargs):
                if self.dummy_bid is not None:
                    begin(self.dummy_bid, dummy=True)
                return pre_forward(*args, **kwargs)

            self.capture_stack.enter_context(patch.object(runner.kv_connector, "pre_forward", before_forward))

        for obj, name, fn in [
            (runner, "execute_model", observe_execute),
            (runner_module, "dispatch_cg_and_sync_dp", observe_dispatch),
            (timer, "record_start", begin),
            (timer, "record_end", finish),
        ]:
            self.capture_stack.enter_context(patch.object(obj, name, fn))

    def simrl_workload_end(self):
        import torch

        self.capture_stack.close()
        torch.cuda.synchronize()
        if not self.steps or self.steps.keys() != self.events.keys():
            raise ValueError("Incomplete worker trajectory.")
        times = {k: a.elapsed_time(b) for k, (a, b, _) in self.events.items()}
        if min(times.values()) <= 0:
            raise ValueError("Invalid GPU timer window.")
        rank = torch.distributed.get_rank()
        (self.work_dir / f"steps-rank{rank}.json").write_text(json.dumps(self.steps, separators=(",", ":")))
        (self.work_dir / f"times-rank{rank}.json").write_text(json.dumps(times, separators=(",", ":")))
        if self.submission_probe:
            info = dict(monitored=self.jit_observer, events=self.compile_events)
            (self.work_dir / f"compilation-rank{rank}.json").write_text(json.dumps(info))
            (self.work_dir / f"submissions-rank{rank}.json").write_text(
                json.dumps(self.submissions, separators=(",", ":"))
            )
        if self.sample_inputs:
            (self.work_dir / f"sample-inputs-rank{rank}.json").write_text(json.dumps(self.sample_inputs))
        if self.route_steps:
            (self.work_dir / f"expert-routes-rank{rank}.json").write_text(json.dumps(self.route_steps))
        self.events.clear()
