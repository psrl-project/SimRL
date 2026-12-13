"""Capture per-layer expert assignments on an independent calibration pass."""


def source_rows(ids, sizes, replica):
    """Some All-to-All backends gather router logits before selecting experts."""
    local = sizes[replica]
    if ids.shape[0] == local:
        return ids
    if ids.shape[0] == sum(sizes):
        offset = sum(sizes[:replica])
        return ids[offset : offset + local]
    raise ValueError("Router tokens do not match the local or gathered DP input.")


class RouteHistograms:
    def __init__(self, model, device):
        import torch
        from vllm.distributed import get_dp_group
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

        dp = get_dp_group()
        placement = {}
        routers = {}
        for name, module in model.named_modules():
            router = module if isinstance(module, BaseRouter) else getattr(module, "router", None)
            if isinstance(router, BaseRouter):
                routers.setdefault(id(router), (name, router))
            if isinstance(module, RoutedExperts):
                count = int(module.global_num_experts)
                if module._expert_map is None and module.local_num_experts != count:
                    raise ValueError(f"Missing expert placement at {name}.")
                local = (
                    list(range(count))
                    if module._expert_map is None
                    else [i for i, v in enumerate(module._expert_map.tolist()) if v >= 0]
                )
                placement[name.rsplit(".", 1)[0]] = (count, local)
        if not routers or set(name for name, _ in routers.values()) != set(placement):
            raise ValueError("Expert routers and expert placement do not match.")
        self.layers = {}
        for name, router in routers.values():
            count, local = placement[name]
            histogram = torch.zeros(count, dtype=torch.int64, device=device)
            row = dict(histogram=histogram, local=local, top_k=0)
            self.layers[name] = row
            previous = router.capture_fn

            def collect(ids, row=row, previous=previous):
                if previous:
                    previous(ids)
                row["top_k"] = ids.shape[-1]
                if dp.world_size > 1:
                    metadata = get_forward_context().dp_metadata
                    if metadata is None:
                        raise ValueError("Missing DP source sizes during routing.")
                    ids = source_rows(ids, metadata.num_tokens_across_dp_cpu.tolist(), dp.rank_in_group)
                indices = ids.reshape(-1).long()
                row["histogram"].scatter_add_(0, indices, torch.ones_like(indices))

            router.set_capture_fn(collect)

    def reset(self):
        for row in self.layers.values():
            row["histogram"].zero_()

    def snapshot(self):
        result = {}
        for name, row in self.layers.items():
            counts = row["histogram"].tolist()
            top_k = row["top_k"]
            if not top_k or not sum(counts) or sum(counts) % top_k:
                raise ValueError(f"Incomplete routing observation at {name}.")
            result[name] = dict(counts=counts, tokens=sum(counts) // top_k, top_k=top_k, local=row["local"])
        return result
