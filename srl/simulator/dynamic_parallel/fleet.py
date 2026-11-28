"""Owning every TP slot a run may use, and reshaping which GPU-disjoint subset is awake.

A slot's TP degree never changes: `SlotFleet` builds one `PythonRolloutInstance` per slot at
construction and never discards or renumbers it, so per-instance telemetry history (`step_stats`,
`instance_id`) lines up for the whole run -- `Simulator.instances[event.instance_id]` indexing
depends on this. A sleeping slot holds no requests and produces no events
(`Simulator._seed_events` already skips `n_active == 0`), so its telemetry row stays flat at zero
until it wakes.

Reshaping costs real work: `abort_all` drops the KV of every request leaving an awake slot,
charging `reprefill_tokens` exactly the way a weight-update rebuild always has (see
`component/rollout/engine/instance.py:abort_all`). The caller must re-enqueue the returned
requests into the router. What a wake costs in sim time is the coordinator's business, not this
class's: it moves the slot through `WAKING` and the router cannot place on it until it is awake.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...component.coordinator import Coordinator, ResourceId, Role, Transition
from ...component.rollout.engine import PythonRolloutInstance, Request

if TYPE_CHECKING:
    from ...cost.rollout.base import RolloutCostModel


@dataclass(frozen=True)
class ReshapeResult:
    """What one reshape did, for the caller that must report and re-enqueue it."""

    transition: Transition
    ready: dict[ResourceId, float]
    aborted: list[Request]


class SlotFleet:
    """Owns every slot's instance, and reshapes the awake subset through the coordinator."""

    def __init__(
        self,
        coordinator: Coordinator,
        cost_models: dict[int, "RolloutCostModel"],
        kv_blocks_per_tp: dict[int, int],
        instance_cfg: dict,
        t: float = 0.0,
    ) -> None:
        """
        Build every slot's instance once.

        Args:
            coordinator: The authority on which slots are awake. Its table is the slot
                catalogue, so this fleet cannot disagree with it about GPUs or ids.
            cost_models: TP degree -> cost model, one per degree the table declares.
            kv_blocks_per_tp: TP degree -> KV capacity in blocks while a slot of that degree is
                awake. Sized by the caller for whatever memory model the run assumes (e.g. a
                sleeping slot releasing its memory back to the pool via vLLM sleep mode).
            instance_cfg: Engine knobs shared by every instance (token budget, block size,
                admission gates, prefix caching, eviction).
            t: Simulation time every instance starts at.
        """
        self._coordinator = coordinator
        self._table = coordinator.table
        self._cost_models = cost_models
        self._kv_blocks_per_tp = kv_blocks_per_tp
        self._instance_cfg = instance_cfg
        widths = {len(self._table.by_id[resource].gpus) for resource in self._table.rollout}
        unknown = sorted(widths - set(cost_models))
        if unknown:
            raise ValueError(f"Slot table uses TP {unknown} but no cost model was supplied for it.")
        unknown_kv = sorted(widths - set(kv_blocks_per_tp))
        if unknown_kv:
            raise ValueError(f"Slot table uses TP {unknown_kv} but no KV capacity was supplied for it.")

        self._by_instance_id: dict[int, PythonRolloutInstance] = {
            resource.index: self._new_instance(resource) for resource in self._table.rollout
        }
        for inst in self._by_instance_id.values():
            inst.t_local = t
        self.n_reshapes = 0
        self.n_heterogeneous_awakes = 0

    @property
    def table(self):
        return self._table

    @property
    def instances(self) -> list[PythonRolloutInstance]:
        """Every slot's instance, in slot-id order -- what `Simulator.instances` binds to.

        Fixed length and fixed order for the whole run: position `i` is always slot id `i`'s
        instance, awake or not, which is what keeps `Simulator`'s index-by-instance-id bookkeeping
        valid across a reshape.
        """
        return [self._by_instance_id[resource.index] for resource in self._table.rollout]

    @property
    def awake_instances(self) -> list[PythonRolloutInstance]:
        """Instances the coordinator currently serves rollout from."""
        return [self._by_instance_id[iid] for iid in self._coordinator.awake_rollout()]

    @property
    def awake_resources(self) -> frozenset[ResourceId]:
        """Rollout resources the coordinator wants awake, including any still mid-wake."""
        return frozenset(
            resource for resource in self._coordinator.desired if resource.role is Role.ROLLOUT
        )

    def reshape(self, target: frozenset[ResourceId], t: float) -> ReshapeResult:
        """
        Change which rollout slots serve, aborting everything on the ones leaving.

        Args:
            target: Rollout resources to wake. Everything else in the fleet is put to sleep.
                Training's own state is left alone, so a reshape never takes training's GPUs.
            t: Current simulation time.

        Returns:
            ReshapeResult: The applied transition, when each touched resource reaches its
                target state, and the requests aborted off the slots leaving. The caller must
                re-enqueue those requests into the router and report the transition.
        """
        fixed = frozenset(
            resource for resource in self._coordinator.desired if resource.role is not Role.ROLLOUT
        )
        # A planner reasons about rollout alone, so it can name a slot training currently
        # holds. Dropping that slot keeps the transition disjoint. The next plan sees the
        # smaller awake set and can split or stay put as it likes.
        for resource in fixed:
            target = frozenset(target) - self._table.conflicts_of(resource)
        keep = frozenset(target) | fixed
        transition = self._coordinator.plan(keep)
        aborted: list[Request] = []
        for resource in sorted(transition.to_sleep):
            if resource.role is not Role.ROLLOUT:
                raise AssertionError(f"A reshape tried to sleep non-rollout resource {resource}.")
            aborted.extend(self._by_instance_id[resource.index].abort_all(requeue=False))
        ready = self._coordinator.apply(transition, t)
        self.n_reshapes += 1
        widths = {len(self._table.by_id[resource].gpus) for resource in self.awake_resources}
        if len(widths) > 1:
            self.n_heterogeneous_awakes += 1
        return ReshapeResult(transition=transition, ready=ready, aborted=aborted)

    def _new_instance(self, resource: ResourceId) -> PythonRolloutInstance:
        """Construct the one instance this slot will ever have."""
        cfg = self._instance_cfg
        tp = len(self._table.by_id[resource].gpus)
        return PythonRolloutInstance(
            cost=self._cost_models[tp],
            token_budget=cfg["token_budget"],
            kv_blocks=self._kv_blocks_per_tp[tp],
            block_size=cfg["block_size"],
            max_running=cfg["max_running"],
            max_concurrency=cfg["max_concurrency"],
            instance_id=resource.index,
            tp=tp,
            reject_if_kv_full=cfg["reject_if_kv_full"],
            reject_if_waiting=cfg["reject_if_waiting"],
            reject_if_running_full=cfg["reject_if_running_full"],
            enable_prefix_caching=cfg["enable_prefix_caching"],
            eviction=cfg.get("eviction"),
        )
