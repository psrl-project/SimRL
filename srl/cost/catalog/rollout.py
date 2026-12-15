"""Save vLLM operator orders separately from launch bindings and timing evidence."""

from srl.cost.graph.evidence import digest
from srl.cost.rollout.program.fit import SCHEMA
from srl.cost.rollout.program.lower.topology import ScheduleTemplate
from srl.cost.rollout.program.runtime import ParameterizedRolloutProgram

from .store import partition


def dump(store, artifact):
    program = ParameterizedRolloutProgram(artifact)
    domain = program.body["domain"]
    panels, fields = partition(program.body, {"panels"})
    evidence, rules = partition(fields, {"measurements", "projections", "calibration_prompts", "summary", "coverage"})
    items = []
    for panel, model in zip(panels["panels"], program.panels, strict=True):
        orders = {k: model.schedule_template(g) for k, g in model.graphs.items()}
        bindings = {id(plan): key for key, plan in program.templates.bindings.items()}
        stored = {}
        for key, plan in orders.items():
            link = dict(key=bindings[id(plan)], groups=plan.groups, releases=plan.releases)
            stored[key] = dict(
                order=store.put("fragments", plan.order.record()),
                binding=store.put("implementations", link),
            )
        runtime, header = partition(panel, {"replay", "replay_validation", "prices"})
        table = runtime.pop("prices")
        special, bank = partition(table["body"]["bank"], {"experts"})
        price, impl = partition(
            table["body"], {"prices", "submission", "replay", "outside_ms_per_step", "wall_calibration"}
        )
        impl["bank"] = bank
        items.append(
            dict(
                graphs=stored,
                guards=len(panel["guards"]),
                widths=panel["widths"],
                rules=store.put("implementations", dict(header=header, body=impl)),
                prices=store.put(
                    "prices",
                    dict(
                        panel=runtime, table={k: v for k, v in table.items() if k != "body"}, body=price, bank=special
                    ),
                ),
            )
        )
    return dict(
        kind="rollout",
        deployment=digest(domain),
        model=domain["config"],
        precision=domain.get("dtype"),
        mesh={axis: domain.get(axis, 1) for axis in ("tp", "dp", "ep")},
        window="forward_to_logits",
        digest=artifact["sha256"],
        rules=store.put("implementations", rules),
        prices=store.put("prices", evidence),
        records=items,
    )


def load(store, manifest):
    fields = store.get("implementations", manifest["rules"])
    if digest(fields["domain"]) != manifest["deployment"]:
        raise ValueError("The stored rollout program belongs to a different deployment.")
    fields.update(store.get("prices", manifest["prices"]))
    panels = []
    for rec in manifest["records"]:
        rules = store.get("implementations", rec["rules"])
        prices = store.get("prices", rec["prices"])
        body = dict(rules["body"], **prices["body"])
        body["bank"].update(prices["bank"])
        table = dict(prices["table"], body=body)
        panels.append(dict(rules["header"], **prices["panel"], prices=table))
    program = ParameterizedRolloutProgram(
        dict(schema=SCHEMA, sha256=manifest["digest"], body=dict(fields, panels=panels))
    )
    registry = program.templates
    for model, rec in zip(program.panels, manifest["records"], strict=True):
        if model.graphs.keys() != rec["graphs"].keys():
            raise ValueError("Missing deployment schedule.")
        for key, entry in rec["graphs"].items():
            data = store.get("implementations", entry["binding"])
            order = store.order(entry["order"])
            registry.orders[order.identity] = order
            releases = data["releases"]
            if releases is not None:
                releases = tuple(tuple(map(tuple, row)) for row in releases)
            plan = ScheduleTemplate(order, tuple(map(tuple, data["groups"])), releases)
            bound = registry.bindings.setdefault(data["key"], plan)
            if bound != plan:
                raise ValueError("Inconsistent shared rollout binding.")
            model.install_template(key, bound)
    return program
