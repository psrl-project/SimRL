"""Collect phase windows independently of compiler and module instrumentation."""

from collections import Counter
from pathlib import Path

from .capture_hooks import CaptureHooks, _event


class StepWindowCapture(CaptureHooks):
    """Bind the complete callback timeline including work after the optimizer."""

    def __init__(self, output, rank):
        super().__init__(output, rank)
        self.rows = []
        self._post_update_collectives()

    def _post_update_collectives(self):
        import inspect
        from functools import wraps

        import torch.distributed as dist

        def register(name):
            op = getattr(dist, name)
            signature = inspect.signature(op)

            @wraps(op)
            def capture(*args, **kwargs):
                if not self.active or not self.after_update:
                    return op(*args, **kwargs)
                call = signature.bind(*args, **kwargs)
                group = call.arguments.get("group")
                members = (
                    dist.get_process_group_ranks(group) if group is not None else list(range(dist.get_world_size()))
                )
                if len(members) == 1:
                    return op(*args, **kwargs)
                if call.arguments.get("async_op", False):
                    raise ValueError("Post-update asynchronous communication needs an explicit completion edge.")
                tensor = call.arguments.get("tensor")
                shape = list(tensor.shape) if tensor is not None else None
                label = {
                    "members": members,
                    "op": name,
                    "shape": shape,
                    "reduce_op": str(call.arguments.get("op", "")),
                    "dtype": str(tensor.dtype) if tensor is not None else None,
                    "src": call.arguments.get("src"),
                }
                start = _event()
                value = op(*args, **kwargs)
                self.spans.append(("sync", -1, name, start, _event(), label))
                return value

            self._patch(dist, name, capture)

        for name in ("all_reduce", "barrier", "broadcast"):
            register(name)

        def guard(name):
            original = getattr(dist, name)

            @wraps(original)
            def checked(*args, **kwargs):
                if self.active and self.after_update:
                    raise ValueError(f"Post-update communication {name!r} needs a supported binding before repricing.")
                return original(*args, **kwargs)

            self._patch(dist, name, checked)

        for name in (
            "all_gather",
            "all_gather_into_tensor",
            "all_gather_object",
            "all_to_all",
            "all_to_all_single",
            "reduce_scatter",
            "reduce_scatter_tensor",
            "reduce",
            "gather",
            "scatter",
            "batch_isend_irecv",
            "isend",
            "irecv",
            "send",
            "recv",
        ):
            if hasattr(dist, name):
                guard(name)

    def begin(self, index, layout):
        self.after_update = False
        self.active = True
        self.plan = layout
        self.spans = []
        self.origin = _event()
        self.windows = []
        self.micro_indices = Counter()
        self.boundary = self.origin
        self.label = "sync"
        self.micro = -1
        self.first_collective = 0

    def phase(self, name):
        if self.label == "optimizer" and name == "sync":
            self.after_update = True
        stamp = _event()
        self.windows.append(
            (
                self.label,
                self.micro,
                self.boundary,
                stamp,
                self.spans[self.first_collective :],
            )
        )
        self.label = name
        self.micro = self.micro_indices[name] if name in ("forward", "backward") else -1
        self.micro_indices[name] += 1
        self.boundary = stamp
        self.first_collective = len(self.spans)

    def end(self):
        import json

        import torch

        self.phase("end")
        self.active = False
        torch.cuda.synchronize()
        events = []
        for phase, micro, a, b, calls in self.windows:
            pieces = []
            cursor = a
            for _, _, _, entry, leave, call in calls:
                pieces.append(
                    dict(
                        local_ms=cursor.elapsed_time(entry),
                        collective_ms=entry.elapsed_time(leave),
                        **call,
                    )
                )
                cursor = leave
            events.append(
                {
                    "phase": phase,
                    "micro": micro,
                    "pieces": pieces,
                    "local_ms": cursor.elapsed_time(b),
                }
            )
        self.rows.append(
            {"layout": self.plan, "windows": events, "routes": [{} for _ in range(self.micro_indices["forward"])]}
        )
        path = Path(self.output) / f"windows-{self.rank}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "rank": self.rank,
                    "mesh": {},
                    "layers": [],
                    "steps": self.rows,
                    "post_update_binding": 1,
                }
            )
        )
        tmp.replace(path)
