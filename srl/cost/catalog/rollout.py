"""Store each observable vLLM execution order once, separately from calibration panels."""

from srl.cost.graph.evidence import digest
from srl.cost.rollout.program.fit import SCHEMA
from srl.cost.rollout.program.runtime import ParameterizedRolloutProgram

from .store import partition


def dump(store, artifact):
    program = ParameterizedRolloutProgram(artifact)
    domain = program.body["domain"]
    library, fields = partition(program.body, {"panels", "graphs"})
    evidence, rules = partition(fields, {"measurements", "projections", "calibration_prompts", "summary", "coverage"})
    graphs = {
        mode: {rank: store.put("fragments", record) for rank, record in ranks.items()}
        for mode, ranks in library["graphs"].items()
    }
    items = []
    for panel in library["panels"]:
        table = panel["prices"]
        bank = table["body"]["bank"]
        # A width, grid, kernel choice or new prompt changes only the price object.
        implementations, rates = partition(bank, {"bindings"})
        bindings = {k: store.put("implementations", recipe) for k, recipe in implementations["bindings"].items()}
        prices = dict(panel, prices=dict(table, body=dict(table["body"], bank=rates)))
        items.append(dict(bindings=bindings, prices=store.put("prices", prices)))
    return dict(
        kind="rollout",
        deployment=digest(domain),
        model=domain["config"],
        precision=domain.get("dtype"),
        mesh={axis: domain.get(axis, 1) for axis in ("tp", "dp", "ep")},
        window="forward_to_logits",
        digest=artifact["sha256"],
        graphs=graphs,
        rules=store.put("implementations", rules),
        prices=store.put("prices", evidence),
        records=items,
    )


def load(store, manifest):
    fields = store.get("implementations", manifest["rules"])
    if digest(fields["domain"]) != manifest["deployment"]:
        raise ValueError("The stored rollout program belongs to a different deployment.")
    fields.update(store.get("prices", manifest["prices"]))
    orders, graphs = {}, {}
    for mode, ranks in manifest["graphs"].items():
        graphs[mode] = {}
        for rank, key in ranks.items():
            order = store.order(key)
            orders[mode, rank] = order
            graphs[mode][rank] = order.record()
    panels = []
    for rec in manifest["records"]:
        panel = store.get("prices", rec["prices"])
        bank = panel["prices"]["body"]["bank"]
        bank["bindings"] = {k: store.get("implementations", key) for k, key in rec["bindings"].items()}
        panels.append(panel)
    return ParameterizedRolloutProgram(
        dict(schema=SCHEMA, sha256=manifest["digest"], body=dict(fields, graphs=graphs, panels=panels)),
        orders=orders,
    )
