"""Compile local FX partitions into shape functions and check their physical coverage."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache

from srl.cost.graph.evidence import digest
from srl.cost.rollout.program.lower.regions import verify_regions

from .interfaces import bind_interface
from .partitions import structures
from .replica_steps import world_size


class ModelProgram:
    """One symbol table per rank. All dimensions in these tables have already been sharded."""

    def __init__(self, ranks):
        if not ranks or not all(ranks):
            raise ValueError("A model program must contain all rank programs.")
        self.ranks = ranks
        self.bound = lru_cache(maxsize=64)(self._bind)

    @classmethod
    def capture(cls, root, domain):
        size = world_size(domain)
        workers = {v["rank"]: v for v in domain["ranks"]}
        if set(workers) != set(range(size)) or len(domain["ranks"]) != size:
            raise ValueError("Deployment is missing worker programs.")
        definitions = structures(root, range(size), workers=workers)
        return cls([definitions[r] for r in range(size)])

    def _bind(self, rank, padded):
        return {name: bind_interface(info["interface"], padded) for name, info in self.ranks[rank].items()}

    def bind(self, layout):
        if len(layout.ranks) != len(self.ranks):
            raise ValueError("Unequal number of ranks in layout and model program.")
        return tuple(self.bound(rank, row.padded) for rank, row in enumerate(layout.ranks))

    def inspect(self, layout):
        """Expose concrete projection and communication geometry without reading timing data."""
        ranks = []
        for r, regions in enumerate(self.bind(layout)):
            row = layout.ranks[r]
            ranks.append(
                dict(
                    dimensions=row.binding().dims,
                    attention=[(c, q) for c, _, q in row.rows],
                    slots=row.slots,
                    regions={
                        name: dict(
                            projections=region.gemms,
                            collectives=region.collectives,
                            parents=self.ranks[r][name]["parents"],
                            states=self.ranks[r][name]["states"],
                        )
                        for name, region in regions.items()
                    },
                )
            )
        return ranks

    def validate(self, model):
        bank = model.bank
        if bank.get("rejected"):
            raise ValueError("Unattributed device activity in a calibration panel.")
        labels = bank["labels"]
        if any(digest(label)[:24] != key for key, label in labels.items()):
            raise ValueError("Physical implementation label does not match its identity.")
        coverage = {}
        for key, graph in model.rows.items():
            if digest(dict(graph, nodes=list(graph["nodes"]))) != key:
                raise ValueError("Physical graph does not match its content hash.")
            coverage[key] = verify_regions(graph, labels, self.ranks)
        return coverage

    def channels(self, layout, graph, labels):
        """Bind the actual input payload for each compiler collective at this layout."""
        indexed = defaultdict(list)
        for rank, regions in enumerate(self.bind(layout)):
            for owner, region in regions.items():
                for name, op, group, size in region.collectives:
                    indexed[rank, owner, op].append((name, group, size))
        result = []
        consumed = Counter()
        for i, (_, cells) in enumerate(graph["nodes"]):
            if len(cells) <= 1:
                continue
            inputs = []
            for pid, _ in cells:
                rank, _, _, owner, _, channel = labels[pid][:6]
                op = channel[1].split("/")[0].replace("_", "")
                if not owner.startswith("fx/") or op in ("dispatch", "combine"):
                    continue
                key = (rank, owner, op)
                pos = consumed[key]
                if pos >= len(indexed[key]):
                    raise ValueError(f"Unbound collective {key!r}.")
                name, group, size = indexed[key][pos]
                inputs.append((rank, group, size, owner, name))
                consumed[key] += 1
            if inputs:
                if len(inputs) != len(cells) or len({(v[1], v[2]) for v in inputs}) != 1:
                    raise ValueError("Collective participants disagree on group or payload size.")
                result.append(dict(node=i, operation=op, members=[v[0] for v in inputs], bytes=inputs[0][2]))
        if consumed != Counter({key: len(group) for key, group in indexed.items()}):
            raise ValueError("A compiler collective has no physical rendezvous.")
        return result

    def vocabulary_candidate(self, rank: int, padded: int) -> tuple[int, int, str] | None:
        """Propose a local output probe from one FX embedding. Only measured launches can confirm it."""
        candidates = set()
        for owner, info in self.ranks[rank].items():
            for name, op in info["operators"]:
                if op != "embedding":
                    continue
                tensors = self.bound(rank, padded)[owner].tensors
                outputs = tensors.get(name, ())
                if len(outputs) != 1 or len(outputs[0][1]) != 2 or outputs[0][1][0] != padded:
                    continue
                dtype, (_, hidden) = outputs[0]
                if dtype not in {"bfloat16", "float16", "float32"}:
                    continue
                interface = info["interface"]
                for arg in info["tensor_edges"].get(name, ()):
                    if arg not in interface["inputs"]:
                        continue
                    for kind, shape in interface["tensors"].get(arg, ()):
                        if kind == dtype and len(shape) == 2 and shape[1] == str(hidden) and shape[0].isdecimal():
                            candidates.add((int(shape[0]), hidden, dtype))
        return candidates.pop() if len(candidates) == 1 else None

    def router_operand(self, rank, owner, layer, padded):
        """Identify a candidate hidden-state matrix for an opaque MoE call, without guessing its backend."""
        info = self.ranks[rank].get(owner, {})
        calls = [name for name, op in info.get("operators", ()) if op == "vllm::moe_forward"]
        modules = info.get("expert_modules", ())
        if len(calls) != 1 or len(modules) != 1:
            return None
        suffix = modules[0].removeprefix("L['self'].")
        if layer != suffix and not layer.endswith("." + suffix):
            return None
        op = calls[0]
        tensors = self.bound(rank, padded)[owner].tensors
        matrices = [
            tensor for arg in info["tensor_edges"][op] for tensor in tensors.get(arg, ()) if len(tensor[1]) == 2
        ]
        if len(matrices) != 1 or tensors.get(op) != tuple(matrices):
            return None
        dtype, (rows, hidden) = matrices[0]
        if rows != padded or dtype not in {"bfloat16", "float16", "float32"}:
            return None
        return rows, hidden, dtype

    def projections(self, layout):
        result = {}
        for rank, regions in enumerate(self.bind(layout)):
            for owner, region in regions.items():
                info = self.ranks[rank][owner]["interface"]
                for op, name, operand, weight in info["linears"]:
                    if op != "linear":
                        continue
                    dtype = region.tensors[operand][0][0]
                    if dtype == region.tensors[weight][0][0] == region.tensors[name][0][0]:
                        result[rank, owner, name] = (*region.gemms[name], dtype)
        return result

    def summary(self):
        return [
            dict(
                regions=len(regions),
                operators=sum(len(v["operators"]) for v in regions.values()),
                states=dict(
                    Counter(
                        kind
                        for v in regions.values()
                        for _, reads, writes in v["states"]
                        for _, kind in writes
                        if kind in {"kv", "conv", "recurrent"}
                    )
                ),
                projections=sum(len(v["interface"]["linears"]) for v in regions.values()),
                collectives=sum(len(v["interface"]["collectives"]) for v in regions.values()),
                sharding="rank_local",
            )
            for regions in self.ranks
        ]
