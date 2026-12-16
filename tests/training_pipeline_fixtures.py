"""Build independent, aligned pipeline inventories and measurement windows for tests."""

import gzip
import json
from collections import Counter
from copy import deepcopy

from srl.cost.training.megatron.program.fit import compile_program
from srl.cost.training.megatron.program.runtime import TrainingProgram


def _inventory(pp, count, width=1):
    cfg = dict(
        tp=1,
        dp=1,
        pp=pp,
        ep=1,
        checkpoint="unit",
        packing="bshd",
        optimizer="distributed_adam",
        seq_length=512,
        warmup=0,
        micro_batch_size=width,
        num_microbatches=count,
    )
    ranks = []
    for r in range(pp):
        mesh = dict(
            pp=list(range(pp)),
            tp=[r],
            ep=[r],
            dp=[r],
            replica=0,
            stage=r,
            pre_process=r == 0,
            post_process=r == pp - 1,
            tied=False,
            sequence_parallel=False,
            pipeline_device=dict(host="test", gpu=r),
        )
        ranks.append(
            dict(
                rank=r,
                mesh=mesh,
                device="unit",
                torch_version="2",
                cuda="12",
                deployment=cfg,
                placement=[],
                model=dict(num_hidden_layers=pp, hidden_size=8),
                layers=[dict(index=0, global_index=r, attention="Attention", mlp="MLP")],
            )
        )
    return ranks


def _write(path, data):
    with gzip.open(path, "wt") if path.suffix == ".gz" else path.open("w") as stream:
        json.dump(data, stream)


def _rows(size, count=2, width=1, offset=0):
    batches = [
        dict(
            lengths=[size - 1] * width,
            attention_lengths=[size] * width,
            token_rows=size * width,
            samples=[offset + width * i + k for k in range(width)],
        )
        for i in range(count)
    ]
    return [dict(rank=r, replica=0, microbatches=deepcopy(batches)) for r in (0, 1)]


def _sample(r, size, width, *, clean=False, offset=0, count=2):
    # Independent PP2 order. The gradient for the previous microbatch travels with the next activation.
    actions = ["F", (0, None)] if r == 0 else [(0, None), "F", "B"]
    for i in range(1, count):
        duplex = (i, i - 1)
        actions.extend(["F", duplex, "B"] if r == 0 else [duplex, "F", "B"])
    actions.append((None, count - 1))
    if r == 0:
        actions.append("B")
    windows, calls, tensors = [], [], {}
    counters = Counter()

    def emit(phase, ops, elapsed=0.01):
        micro = counters[phase] if phase in ("forward", "backward") else -1
        counters[phase] += 1
        if clean:
            windows.append(dict(phase=phase, micro=micro, local_ms=elapsed, pieces=[]))
            return
        chunks = []
        for i, name in enumerate(ops.split()):
            layer = 0 if name.startswith(("mlp", "attention")) else -1
            chunks.append(dict(layer=layer, op=name, us=1.0))
            if name.endswith("_grad") or name in ("embedding", "attention", "mlp", "final_norm", "projection"):
                for axis in ("input", "output") if phase == "forward" else ("gradient",):
                    tensors[f"{len(windows)}/{i}/{axis}"] = ["torch.bfloat16", [size, width, 8]]
        windows.append(dict(phase=phase, micro=micro, chunks=chunks))

    emit("sync", "zero_optimizer zero_buffer")
    for j, action in enumerate(actions):
        if action == "F":
            ops = "embedding attention mlp" if r == 0 else "attention mlp final_norm projection loss reduce_loss"
            emit("forward", ops, size * width)
        elif action == "B":
            ops = (
                "mlp_grad attention_grad embedding_grad"
                if r == 0
                else "loss_grad projection_grad final_norm_grad mlp_grad attention_grad"
            )
            emit("backward", ops, size * width * 2)
        else:
            wire = dict(dtype="torch.bfloat16", shape=[size, width, 8], bytes=size * width * 16)
            calls.append(
                dict(
                    peer=1 - r,
                    downstream=r == 0,
                    implementation=dict(backend="test", variable=True),
                    forward=wire if action[0] is not None else None,
                    backward=wire if action[1] is not None else None,
                )
            )
            emit("pipeline", "pipeline_envelope", 0.1 * size * width + r * 100)
        emit("sync", "finalize_gradients" if j == len(actions) - 1 else "sync_envelope")
    emit("optimizer", "optimizer_update", 0.5)
    emit("sync", "sync_envelope")
    return dict(
        layout=_rows(size, width=width, offset=offset, count=count)[r],
        windows=windows,
        pipeline=calls,
        routes=[{} for _ in range(count)],
        offload={},
        interfaces=tensors,
    )


def _capture(root, width=1, count=2):
    native, clean = root / "native", root / "cal"
    native.mkdir(parents=True)
    clean.mkdir()
    for r, rank in enumerate(_inventory(2, count, width)):
        _write(native / f"inventory-{r}.json", rank)
        for folder in (native, clean):
            _write(
                folder / f"program-environment-{r}.json", dict(rank, pipeline_device=rank["mesh"]["pipeline_device"])
            )
        rows = []
        for step, size in enumerate((8, 16)):
            capture = _sample(r, size, width, offset=step * 1000, count=count)
            _write(native / f"rank-{r}-step-{step}.json.gz", capture)
            rows.append(_sample(r, size, width, clean=True, offset=10000 + step * 1000, count=count))
        _write(clean / f"windows-{r}.json", dict(rank=r, post_update_binding=1, pipeline_binding=1, steps=rows))
    return native, clean


def _program(root, width=1, count=2):
    return TrainingProgram(compile_program(*_capture(root, width, count)))
