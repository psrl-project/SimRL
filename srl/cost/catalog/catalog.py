"""CPU-only graph library. Publication and online evaluation are separate operations."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from srl.cost.graph.evidence import read, save
from srl.cost.rollout.program.fit import SCHEMA as ROLLOUT_SCHEMA
from srl.cost.training.megatron.program.runtime import TrainingProgram

from . import rollout, training
from .search import search
from .store import SCHEMA, ObjectStore


def _build(store, sources):
    if isinstance(sources, (str, Path)):
        sources = [sources]
    paths = tuple(map(Path, sources))
    if not paths:
        raise ValueError("A deployment needs calibrated programs.")
    if len(paths) == 1:
        artifact = read(paths[0])
        if artifact.get("schema") == ROLLOUT_SCHEMA:
            return rollout.dump(store, artifact)
    return training.dump(store, [TrainingProgram.load(p) for p in paths])


class GraphCatalog:
    """Pin a version on open. Lazily hydrate or explicitly preload candidates for strategy searches."""

    def __init__(self, root, version=None):
        self._store = ObjectStore(root)
        self.version, self._index = self._store.index(version)
        self._manifests = {}
        self._fragments = {}
        self._loaded = {}
        self._prepared = {}

    @classmethod
    def publish(cls, root, sources):
        """Publish only after reading every object back through the online loader."""
        if not sources or not all(isinstance(n, str) and n.strip() for n in sources):
            raise ValueError("Provide at least one named deployment.")
        store = ObjectStore(root)
        index = {name: store.put("deployments", _build(store, paths)) for name, paths in sources.items()}
        version = store.put("versions", dict(schema=SCHEMA, deployments=index))
        snapshot = cls(root, version)
        snapshot.preload()
        save(store.root / "catalog.json", dict(version=version))
        return snapshot

    @property
    def names(self):
        return tuple(self._index)

    def manifest(self, name):
        """Return a detached description so a caller cannot change a pinned strategy."""
        return deepcopy(self._manifest(name))

    def _manifest(self, name):
        if name not in self._manifests:
            self._manifests[name] = self._store.get("deployments", self._index[name])
        return self._manifests[name]

    def program(self, name):
        """Hydrate one stored inference program or a training library with its original simulator interface."""
        if name not in self._loaded:
            manifest = self._manifest(name)
            if manifest["kind"] == "rollout":
                program = rollout.load(self._store, manifest)
            elif manifest["kind"] == "training":
                program = training.load(self._store, manifest, self._fragments)
            else:
                raise ValueError("Unknown program in catalog.")
            self._loaded[name] = program
        return self._loaded[name]

    def for_simulation(self, name, *, track_visits=False, peak_memory_bytes=0):
        """Keep clock histories private while reusing the same CPU execution library."""
        from srl.cost.training.megatron.program.adapter import ProgramTrainingCost

        program = self.program(name)
        if self._manifest(name)["kind"] == "rollout":
            return program.for_simulation()
        return ProgramTrainingCost.from_artifact(
            program, track_visits=track_visits, peak_memory_bytes=peak_memory_bytes
        )

    def preload(self, names=None):
        """Load operators and observed panels without a checkpoint, GPU or target layout."""
        for name in self.names if names is None else names:
            if name in self._prepared:
                continue
            item = self.program(name)
            if self._manifest(name)["kind"] == "rollout":
                info = item.preload()
            else:
                info = dict(
                    topologies=len({p.topology for p in item.programs}),
                    bindings=len({id(unit) for p in item.programs for unit in p.units.values()}),
                    prepared=sum(len(p.surfaces) for p in item.programs),
                )
            self._prepared[name] = info
        return dict(version=self.version, fragments=len(self._store.orders), prepared=deepcopy(self._prepared))

    def search(self, names, workload, *, gpu_limit=None, engine_state="warm", track_visits=False, widths=None):
        """Compare a fixed workload. Missing evidence is returned alongside the ranked subset."""
        return search(self, names, workload, gpu_limit, engine_state, track_visits, widths)
