"""Shared rank-local captures and independent price intervals for rollout tests."""

from copy import deepcopy

from srl.cost.graph.evidence import digest, save
from srl.cost.rollout.program.fit import describe
from srl.cost.rollout.program.layout import StepLayout
from srl.cost.rollout.program.lower.bank import BankBuilder
from srl.cost.rollout.program.model import ModelProgram

OWNER = "fx/0/part"


def compile_bank(observations):
    bank = BankBuilder()
    for key, graph in observations["graphs"].items():
        bank.add(key, graph, observations["labels"])
    return bank.record(**{k: v for k, v in observations.items() if k != "graphs"})


def interface(width="8"):
    return dict(
        axis="s7",
        tensors={
            "x": [["bfloat16", ["s7", width]]],
            "w": [["bfloat16", ["16", "8"]]],
            "y": [["bfloat16", ["s7", "16"]]],
        },
        inputs=["x", "w"],
        outputs=["y"],
        linears=[["linear", "y", "x", "w"]],
        collectives=[["ar", "allreduce", "y", "tp"]],
    )


def layout(n=2, kv=13):
    return StepLayout.from_step(dict(layout=[[kv + i, 5 + i, 1] for i in range(n)], dispatch=["FULL", n]), 2)


def fixture():
    domain = {"tp": 2, "config": "model", "ranks": [{"rank": r} for r in range(2)]}
    part = dict(
        parents=[],
        states=[],
        operators=[["y", "linear"], ["ar", "all_reduce"]],
        interface=interface(),
        tensor_edges={},
        state_edges={},
    )
    program = ModelProgram([{OWNER: deepcopy(part)} for _ in range(2)])
    labels = {}
    prices = {}

    def cell(rank, kind, index, first, last):
        group = [[0, 1], "allreduce"] if kind == "comm" else None
        label = [rank, "FULL", kind, OWNER, [["kernel", kind, [32]]], group, [0, index]]
        tag = digest(label)[:24]
        labels[tag] = label
        if kind == "attention":
            prices[tag] = [[[2, 2, "decode", 2, 29, 15, 1], first], [[2, 2, "decode", 2, 61, 31, 1], last]]
        else:
            prices[tag] = [[[2, 2, "decode", 1], first]]
        return [tag, [1]]

    graph = dict(
        nodes=[
            [[], [cell(0, "compute", 0, 9, 9)]],
            [[], [cell(1, "compute", 0, 11, 11)]],
            [[0], [cell(0, "attention", 1, 8, 12)]],
            [[1], [cell(1, "attention", 1, 5, 20)]],
            [[2, 3], [cell(0, "comm", 2, 4, 4), cell(1, "comm", 2, 5, 5)]],
            [[4], [cell(1, "compute", 3, 3, 3)]],
        ],
        launch_kinds=[[1], [1, 2]],
        release_slots=[[[0, 0]], [[0, 0]], [[0, 0]], [[0, 0]], [[0, 0], [0, 0]], [[1, 1]]],
        ends=[[4], [5]],
    )
    key = digest(graph)
    item = layout()
    variants = {item.dispatch: [[list(item.features[4:]), key]]}
    bank = dict(variants=variants, graphs={key: graph}, labels=labels, rejected=[])
    table = {item.dispatch: {key: [[0], [2, 20]]}}
    body = dict(
        domain=domain,
        bank=compile_bank(bank),
        prices=prices,
        submission=dict(offsets_us=table),
        calibration_prompts=["seen"],
        binding_version=2,
        dispatches={"decode/2/2": [["FULL", 2]]},
    )
    artifact = dict(body=body, schema="workload.prices.v4", sha256=digest(body))
    return program, dict(prices=artifact, guards=[describe(item)], widths=[2])


def graph_and_labels(item):
    from srl.cost.rollout.program.pricing import WorkloadPrices

    model = WorkloadPrices(item["prices"])
    row = next(iter(model.rows.values()))
    return dict(row, nodes=[list(packet) for packet in row["nodes"]]), model.bank["labels"]


def capture(tmp, domain, layout, *, prompt="hidden"):
    save(
        tmp / "workload.json",
        dict(
            schema="workload.capture.v1",
            domain=domain,
            sampled=False,
            calls=[dict(api="chat", folder="0", requests=[dict(prompt_digest=prompt)])],
        ),
    )
    for r in range(2):
        step = dict(dispatch=[layout.ranks[r].mode, layout.ranks[r].padded], layout=layout.ranks[r].rows, sample=False)
        save(tmp / "0" / f"steps-rank{r}.json", {"0": step, "1": step})


def independent_interval(*, clear=False, companion=0, raw=False):
    domain = dict(tp=1, config="toy", cuda="a", torch="b", ranks=[dict(rank=0, gpu="GPU", uuid="one")])
    fx = ModelProgram(
        [
            {
                OWNER: dict(
                    parents=[],
                    states=[],
                    operators=[["y", "linear"]],
                    tensor_edges={},
                    state_edges={},
                    interface=dict(interface(), collectives=[]),
                )
            }
        ]
    )
    launch = ["kernel", "local_linear", [32]]
    second = ["kernel", "activation", [32]]
    setup = ["gpu_memset", "Memset (Device)", None]
    sequence = (setup, launch, second) if clear else (launch, second)
    labels = [[0, "NONE", "compute", OWNER, [op], None, [0, i]] for i, op in enumerate(sequence)]
    table = {digest(label)[:24]: label for label in labels}
    *prefix, matrix, activation = table.keys()
    prices = {pid: [] for pid in table}
    bank = dict(variants={}, graphs={}, labels=table)
    guards = []
    offsets = {}
    for offset in (3, 4, 5, 7, 8, 9):
        n = 2 * companion + offset
        rows = [[0, companion, companion]] if companion else []
        rows.append([0, n - companion, n - companion])
        step = StepLayout.from_step(dict(layout=rows, dispatch=["NONE", n]))
        guards.append(describe(step))
        graph = dict(
            nodes=[[[], [[matrix, [n]]]], [[0], [[activation, [2 * n]]]]],
            ends=[[1]],
            release_slots=[[[0, 0]], [[1, 1]]],
            launch_kinds=[[2, 2]],
        )
        if clear:
            graph.update(
                nodes=[[[], [[prefix[0], [4]]]], [[0], [[matrix, [n]]]], [[1], [[activation, [2 * n]]]]],
                ends=[[2]],
                release_slots=[[[0, 0]], [[1, 1]], [[2, 2]]],
                launch_kinds=[[4, 2, 2]],
            )
            prices[prefix[0]].append([[n, len(rows), "prefill", 4], 1.0])
        key = digest(graph)
        bank["graphs"][key] = graph
        bank["variants"][step.dispatch] = [[list(step.features[4:]), key]]
        prices[matrix].append([[n, len(rows), "prefill", n], n + 4.0])
        prices[activation].append([[n, len(rows), "prefill", 2 * n], n * 2.0])
        offsets[step.dispatch] = {key: [[0, 1.0, 2.0] if clear else [0, 1.0]]}
    body = dict(
        domain=domain,
        bank=bank if raw else compile_bank(bank),
        prices=prices,
        calibration_prompts=["cal"],
        submission=dict(offsets_us=offsets),
        binding_version=2,
    )
    panel = dict(
        guards=guards,
        policy=[{}],
        widths=[len(rows)],
        prices=dict(body=body, sha256=digest(body), schema="workload.prices.v4"),
    )
    sizes = range(2 * companion + 5, 2 * companion + 8)
    rows = [dict(shape=[n, 16, 8, "bfloat16"], launches=[[launch, n]], us=n + 4.0) for n in sizes]
    if clear:
        for row in rows:
            row["launches"].insert(0, [setup, 4])
        rows[1].update(launches=[[setup, 4], [["kernel", "different_tile", [32]], 6]], us=15.0)
    data = dict(deployment=digest(domain), tables=[dict(**domain["ranks"][0], cuda="a", torch="b", rows=rows)])
    probes = dict(body=data, sha256=digest(data), schema="workload.projections.v1")
    return fx, panel, probes
