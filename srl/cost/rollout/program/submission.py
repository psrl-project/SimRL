"""Bind CUDA submissions to physical work and freeze their rank-local release times."""

import math
from collections import Counter, defaultdict
from copy import deepcopy
from statistics import median

from .replica_steps import world_size


def launch_kind(api):
    if "GraphLaunch" in api:
        return 1
    if "LaunchKernel" in api or "LaunchCooperativeKernel" in api:
        return 2
    if "Memcpy" in api:
        return 3
    if "Memset" in api:
        return 4
    raise ValueError(f"Unsupported CUDA submission {api!r}.")


def rank_binding(plan):
    """Keep a shared release for work issued by one graph replay, across streams."""
    kinds = {}
    slots = []
    for packet in plan:
        launches = packet["launches"]
        if not launches and packet["signatures"][0][0] != "boundary":
            raise ValueError("Missing CUDA launch for a physical packet.")
        for index, api in launches:
            kind = launch_kind(api)
            if kinds.setdefault(index, kind) != kind:
                raise ValueError("Inconsistent launch binding.")
        indices = [index for index, _ in launches]
        slots.append([min(indices), max(indices)] if indices else [-1, -1])
    if sorted(kinds) != list(range(len(kinds))):
        raise ValueError("Incomplete CUDA submission sequence.")
    return [kinds[i] for i in range(len(kinds))], slots


ENGINE_STATES = ("fresh", "initial", "warm")


class SubmissionHistory:
    """Track process startup and first use of each dispatch without observing target timings."""

    def __init__(self, engine_state="fresh"):
        if engine_state not in ENGINE_STATES:
            raise ValueError(f"Unknown engine state {engine_state!r}.")
        self.engine_state = engine_state
        self.seen = set()
        self.approximated = frozenset()

    def copy(self):
        result = SubmissionHistory(self.engine_state)
        result.seen = self.seen.copy()
        result.approximated = self.approximated
        return result

    def advance(self, dispatch):
        if self.engine_state == "warm" or dispatch in self.seen:
            return "repeated"
        state = "startup" if not self.seen else "first_dispatch"
        self.seen.add(dispatch)
        return "initial_" + state if self.engine_state == "initial" else state


def compilation_events(folder, steps, size):
    """Keep observed JIT callbacks distinct from slow launches and unobserved compilers."""
    from srl.cost.graph.evidence import read

    ranks = [read(folder / f"compilation-rank{r}.json") for r in range(size)]
    if any(row["events"].keys() != steps.keys() for row in ranks):
        raise ValueError("Missing compilation evidence for a rank or step.")
    if any(row["monitored"] is not True for row in ranks):
        raise ValueError("Paired calibration requires an active JIT monitor on every rank.")
    return ranks


def price_state(submission, dispatch, state):
    """Resolve compilation from the calibration process alone."""
    return submission.get("price_states", {}).get(dispatch, {}).get(state, state)


def submission_choice(submission, dispatch, key, state, features):
    """Return the observed regime and any applicable independent calibration decision."""
    observed = price_state(submission, dispatch, state)
    decision = submission.get("selection", {}).get(dispatch, {}).get(key)
    if decision and decision["state"] == observed and tuple(decision.get("features", features)) == tuple(features):
        return observed, decision
    return observed, None


def check_passes(records):
    phases = [record.get("submission_pass") for record in records]
    if not any(phases):
        return False
    if Counter(phases) != Counter(initial=1, primed=1):
        raise ValueError("Pair one initial and one primed submission process.")
    baseline = None
    for record in records:
        rounds = defaultdict(list)
        for call in record["calls"]:
            prompts = tuple(r["prompt_digest"] for r in call["requests"])
            rounds[call["cycle"]].append((call["api"], prompts))
        if len(rounds) < 2 or list(rounds) != list(range(len(rounds))):
            raise ValueError("Each submission pass needs consecutive warmup and replay rounds.")
        if baseline is None:
            baseline = rounds[0]
        if any(rows != baseline for rows in rounds.values()):
            raise ValueError("Submission passes must repeat the same ordered request batches.")
    return True


def calibrate(roots, bank, domain):
    from srl.cost.graph.evidence import digest, read

    from .capture import bucket, features, input_ids, inventory, trajectory

    samples = defaultdict(list)
    prompts = set()
    regimes = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    records = [inventory(root) for root in roots]
    paired = check_passes(records)
    audit = []
    price_states = defaultdict(dict)
    for root, record in zip(roots, records, strict=True):
        stage = record.get("submission_pass")
        history = SubmissionHistory("initial" if stage == "initial" else "fresh")
        if (
            record["domain"] != domain
            or not record.get("submission_probe")
            or record["sampled"]
            or record.get("outer_trace")
        ):
            raise ValueError("Submission calibration requires a dedicated capture of the same deployment.")
        prompts.update(input_ids(record))
        for call in record["calls"]:
            folder = root / call["folder"]
            steps = trajectory(folder, domain)
            ranks = [read(folder / f"submissions-rank{r}.json") for r in range(world_size(domain))]
            jit = compilation_events(folder, steps, len(ranks)) if paired else []
            if any(rows.keys() != steps.keys() for rows in ranks):
                raise ValueError("Missing rank submission windows.")
            for bid, step in steps.items():
                x = features(step)
                dispatch = bucket(x)
                state = history.advance(dispatch)
                if "scope" in bank and dispatch not in bank["scope"]:
                    continue
                variants = bank["variants"].get(dispatch, [])
                candidates = {key for _, key in variants}
                exact = {key for coord, key in variants if tuple(coord) == x[4:]}
                if exact:
                    candidates = exact
                kinds = [[kind for kind, _ in trace[bid]] for trace in ranks]
                matches = [
                    key for key in sorted(candidates)
                    if bank["bindings"][bank["rows"][key][0]]["metadata"]["launch_kinds"] == kinds
                ]
                if not matches:
                    raise ValueError(f"Launch mismatch in {dispatch} for the observed per-rank CUDA sequence.")
                joint = [[t for _, t in trace[bid]] for trace in ranks]
                for offsets in joint:
                    if (
                        not offsets
                        or any(not math.isfinite(t) or t < 0 for t in offsets)
                        or offsets != sorted(offsets)
                    ):
                        raise ValueError("Invalid rank submission timestamps.")
                if paired:
                    events = [row["events"][bid] for row in jit]
                    observed = f"jit_{state}" if any(events) else state
                    if any(events) or state != "repeated" or x[1] in ("prefill", "mixed"):
                        audit.append(
                            dict(
                                stage=stage,
                                cycle=call["cycle"],
                                call=call["folder"],
                                bid=bid,
                                dispatch=dispatch,
                                features=list(x),
                                layout_hash=digest(step["layout"]) if "layout" in step else None,
                                state=state,
                                price_state=observed,
                                monitored=[row["monitored"] for row in jit],
                                events=events,
                                last_us=[row[-1] for row in joint],
                            )
                        )
                    if state == "repeated" and any(events):
                        # A late compilation is evidence, never a steady state observation.
                        continue
                    if price_states[dispatch].setdefault(state, observed) != observed:
                        raise ValueError(f"Inconsistent compilation evidence for {dispatch} in {state}.")
                    state = observed
                for key in matches:
                    if x[1] in ("prefill", "mixed") or (paired and state != "repeated"):
                        regimes[dispatch][key][state].append(joint)
                    if not paired or state == "repeated":
                        for rank, offsets in enumerate(joint):
                            samples[dispatch, key, rank].append(offsets)
    table = {}
    counts = {}
    for dispatch, variants in bank["variants"].items():
        table[dispatch] = {}
        counts[dispatch] = {}
        for key in {key for _, key in variants}:
            rows = [samples[dispatch, key, r] for r in range(world_size(domain))]
            if not all(rows):
                raise ValueError(f"Missing independent submission calibration for {dispatch}.")
            table[dispatch][key] = [
                [median(column) for column in zip(*samples_on_rank, strict=True)] for samples_on_rank in rows
            ]
            counts[dispatch][key] = [len(v) for v in rows]
    result = dict(offsets_us=table, samples_per_rank=counts, regimes_us=regimes, prompts=sorted(prompts))
    if paired:
        result.update(lifecycle="paired", compilation=audit, price_states=dict(price_states))
    return result


def add_startups(artifact, roots):
    """Fill missing first step releases without replacing steady or operator prices."""
    from srl.cost.graph.evidence import digest

    from .capture import inventory, trajectory
    from .layout import StepLayout
    from .runtime import ParameterizedRolloutProgram

    program = ParameterizedRolloutProgram(artifact)
    domain = program.body["domain"]
    panels = list(program.body["panels"])
    prompts = set(program.body["calibration_prompts"])
    for root in roots:
        stages = ("initial", "primed")
        passes = [root / stage for stage in stages]
        records = [inventory(folder) for folder in passes]
        first = []
        for stage, folder, record in zip(stages, passes, records, strict=True):
            if (
                record["domain"] != domain
                or record.get("sampled_routes")
                or record.get("submission_pass") != stage
                or any(record.get(k) != records[0].get(k) for k in ("calibration_waves", "sampling", "seed"))
            ):
                raise ValueError("Startup probes require paired passes on the calibrated deployment.")
            steps = trajectory(folder / record["calls"][0]["folder"], domain)
            first.append(StepLayout.from_step(next(iter(steps.values())), domain["tp"]))
        layout = first[0]
        if layout.signature != first[1].signature or layout.features != first[1].features:
            raise ValueError("The first scheduled layouts differ between startup probes.")
        indices = program.index.get(layout.signature)
        if not indices:
            raise ValueError("Calibrate the physical layout before adding its startup releases.")
        index = program.choose(indices, len(records[0]["calls"][0]["requests"]))
        item = panels[index]
        prices = item["prices"]
        body = prices["body"]
        table = deepcopy(body["submission"])
        bank = body["bank"]
        dispatch = layout.dispatch
        variants = bank["variants"][dispatch]
        if table.get("lifecycle") != "paired" or len({key for _, key in variants}) != 1:
            raise ValueError("Startup probes require a single verified implementation and paired calibration.")
        scoped = dict(bank, variants={dispatch: variants}, scope=[dispatch])
        measured = calibrate(passes, scoped, domain)
        key = variants[0][1]
        target = table["regimes_us"][dispatch][key]
        added = set()
        for state in ("initial_startup", "startup"):
            if target.get(price_state(table, dispatch, state)):
                continue
            observed = price_state(measured, dispatch, state)
            target[observed] = measured["regimes_us"][dispatch][key][observed]
            table["price_states"][dispatch][state] = observed
            added.add(state)
        if not added:
            raise ValueError("The panel already has both startup prices.")
        table["compilation"].extend(row for row in measured["compilation"] if row["state"] in added)
        table["prompts"] = sorted(set(table["prompts"]).union(measured["prompts"]))
        ids = set(body["calibration_prompts"]).union(measured["prompts"])
        prompts.update(ids)
        updated = dict(body, submission=table, calibration_prompts=sorted(ids))
        panels[index] = dict(item, prices=dict(prices, body=updated, sha256=digest(updated)))
    body = dict(program.body, panels=panels, calibration_prompts=sorted(prompts))
    return dict(artifact, body=body, sha256=digest(body))


def representative_submission(scenarios):
    """Choose a complete joint launch record without mixing observations across ranks."""
    ordered = sorted(scenarios, key=lambda rows: max(row[-1] for row in rows))
    return ordered[(len(ordered) - 1) // 2]


def select_non_jit_samples(model, clean_root, clean):
    """Use clean calibration to select a complete launch sequence. Keep raw JIT evidence intact."""
    from srl.cost.graph.evidence import digest

    from .capture import bucket, features, rank_times, trajectory

    submission = model.body["submission"]
    observed = {
        (row["price_state"], tuple(row["features"]))
        for row in submission["compilation"]
        if row["state"] != "repeated"
    }
    repeats = defaultdict(list)
    layouts = defaultdict(set)
    for row in submission["compilation"]:
        layouts[row["dispatch"]].add(row["layout_hash"])
        if row["state"] == "repeated":
            repeats[row["dispatch"]].append(row)
    history = SubmissionHistory()
    selected = {}
    for call in clean["calls"]:
        folder = clean_root / call["folder"]
        steps = trajectory(folder, clean["domain"])
        ranks = rank_times(folder, steps, world_size(clean["domain"]))
        for bid, step in steps.items():
            x = features(step)
            dispatch = bucket(x)
            state = history.advance(dispatch)
            pair = (state, f"initial_{state}")
            regimes = tuple(price_state(submission, dispatch, s) for s in pair)
            jit = regimes != pair
            if x[1] not in ("prefill", "mixed") or any((s, x) not in observed for s in regimes):
                continue
            if jit and regimes != ("jit_first_dispatch", "jit_initial_first_dispatch"):
                continue
            graph, values = model._priced_nodes(x)
            key = graph.key
            samples = submission["regimes_us"][dispatch].get(key, {})
            if any(len(samples.get(k, ())) != 1 for k in regimes):
                continue
            measured = [r[bid] for r in ranks]
            measured_ms = max(measured)
            candidates = {k: max(model._scheduled_ranks(graph, values, samples[k][0])) for k in regimes}
            rows = repeats[dispatch]
            joint = samples.get("repeated", ())
            if (
                state == "first_dispatch"
                and "layout" in step
                and (jit or not model.bank.get("experts"))
                and layouts[dispatch] == {digest(step["layout"])}
                and min(candidates.values()) > measured_ms
                and len(rows) == len(joint)
                and {r["stage"] for r in rows} == {"initial", "primed"}
                and all(tuple(r["features"]) == x for r in rows)
                and all(r["price_state"] == "repeated" for r in rows)
            ):
                margin = min(candidates.values()) - measured_ms
                estimates = [model._scheduled_ranks(graph, values, stamps) for stamps in joint]
                if jit and not _incompatible_jit_probes(rows, samples, regimes, measured, estimates):
                    continue
                times = [max(v) for v in estimates]
                if all(abs(t - measured_ms) < margin for t in times):
                    candidates["repeated"] = times[joint.index(representative_submission(joint))]
            if jit and "repeated" not in candidates:
                continue
            choice = min(candidates, key=lambda k: abs(candidates[k] - measured_ms))
            selected.setdefault(dispatch, {})[key] = dict(
                state=regimes[0],
                choice=choice,
                measured_ms=measured_ms,
                candidates_ms=candidates,
                **(dict(features=list(x), reason="jit_probe_exceeds_clean_window") if jit else {}),
            )
    return selected


def _incompatible_jit_probes(rows, samples, regimes, measured, estimates):
    """Reject a first-use cadence only when neither probe fits the clean calibration window."""
    # A JIT callback proves that compilation occurred, but its latency under instrumentation
    # may be very different. Require two stable repeats in each process and agreement per rank.
    counts = Counter(row["stage"] for row in rows)
    return (
        min(counts["initial"], counts["primed"]) >= 2
        and all(
            offsets[-1] > elapsed * 1000
            for regime in regimes
            for offsets, elapsed in zip(samples[regime][0], measured, strict=True)
        )
        and all(
            elapsed > 0 and abs(duration / elapsed - 1) < 0.05
            for trial in estimates
            for duration, elapsed in zip(trial, measured, strict=True)
        )
    )
