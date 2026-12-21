"""KV capacity: the probe-and-cache path, and the guards on its fallback.

The capacity cannot be derived from a config file. vLLM measures its peak
activation and non-torch memory at startup, and a hybrid model pads its mamba
pages to the attention page. So it is read from a real engine and cached. What
is testable without a GPU is the cache keying, and the refusals that stop the
fallback inventing a number.
"""

from __future__ import annotations

import json

import pytest

from srl.cost.rollout.kv_cache import (
    KvCacheGeometry,
    KvCacheLayout,
    LinearStateSpec,
    kv_blocks_from_memory,
    parameter_bytes_from_checkpoint,
)
from srl.cost.rollout.kv_probe import (
    KvProbeKey,
    checkpoint_fingerprint,
    probe_kv_capacity,
)

pytestmark = pytest.mark.core

H20_MIB = 97_871


def _key(**overrides) -> KvProbeKey:
    base = dict(
        checkpoint_fingerprint="abc123",
        tensor_parallel=1,
        gpu_memory_utilization=0.9,
        max_model_len=32768,
        dtype="bfloat16",
        gpu_name="H20",
        vllm_version="0.26.1",
        block_size=0,
        max_num_batched_tokens=65536,
        max_num_seqs=300,
    )
    base.update(overrides)
    return KvProbeKey(**base)


def _write_checkpoint(tmp_path, *, total_size: int, config: dict | None = None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(json.dumps(config or {"num_hidden_layers": 40}))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}})
    )
    return tmp_path


class TestCacheKey:
    """Every field that moves the measurement must move the key.

    A key that ignores one serves a stale capacity for a different deployment.
    """

    @pytest.mark.parametrize(
        "field,value",
        [
            ("tensor_parallel", 2),
            ("gpu_memory_utilization", 0.85),
            ("max_model_len", 16384),
            ("dtype", "float16"),
            ("gpu_name", "A100"),
            ("vllm_version", "0.27.0"),
            ("block_size", 32),
            ("max_num_batched_tokens", 8192),
            ("max_num_seqs", 1024),
            ("checkpoint_fingerprint", "def456"),
        ],
    )
    def test_each_field_changes_the_digest(self, field: str, value):
        assert _key().digest() != _key(**{field: value}).digest()

    def test_identical_keys_agree(self):
        assert _key().digest() == _key().digest()


class TestCheckpointFingerprint:
    def test_differs_when_weights_change(self, tmp_path):
        a = _write_checkpoint(tmp_path / "a", total_size=1000)
        b = _write_checkpoint(tmp_path / "b", total_size=2000)
        assert checkpoint_fingerprint(a) != checkpoint_fingerprint(b)

    def test_differs_when_architecture_changes(self, tmp_path):
        a = _write_checkpoint(
            tmp_path / "a", total_size=1000, config={"num_hidden_layers": 40}
        )
        b = _write_checkpoint(
            tmp_path / "b", total_size=1000, config={"num_hidden_layers": 32}
        )
        assert checkpoint_fingerprint(a) != checkpoint_fingerprint(b)

    def test_survives_a_copy_to_a_new_path(self, tmp_path):
        """Identity is the weights, not the path: a move must not re-probe."""
        a = _write_checkpoint(tmp_path / "a", total_size=1000)
        b = _write_checkpoint(tmp_path / "elsewhere", total_size=1000)
        assert checkpoint_fingerprint(a) == checkpoint_fingerprint(b)


class TestProbeCache:
    def test_a_cached_entry_is_returned_without_probing(self, tmp_path, monkeypatch):
        """The whole point of the cache: no engine start on a hit."""
        model = _write_checkpoint(tmp_path / "model", total_size=1000)
        cache = tmp_path / "kv.json"

        def explode(*_args, **_kwargs):
            raise AssertionError("probe ran despite a cache hit")

        monkeypatch.setattr("srl.cost.rollout.kv_probe._run_probe", explode)
        monkeypatch.setattr(
            "srl.cost.rollout.kv_probe._vllm_version", lambda: "test-version"
        )
        key = KvProbeKey(
            checkpoint_fingerprint=checkpoint_fingerprint(model),
            tensor_parallel=1,
            gpu_memory_utilization=0.9,
            max_model_len=32768,
            dtype="bfloat16",
            gpu_name="H20",
            vllm_version="test-version",
            block_size=0,
            max_num_batched_tokens=0,
            max_num_seqs=0,
        )
        cache.write_text(
            json.dumps(
                {
                    "schema": 3,
                    "entries": {
                        key.digest(): {
                            "num_gpu_blocks": 409,
                            "block_size": 1056,
                            "is_hybrid": True,
                            "mamba_cache_mode": "align",
                        }
                    },
                }
            )
        )

        got = probe_kv_capacity(model, gpu_name="H20", cache_path=cache)
        assert got.source == "cache"
        assert got.num_gpu_blocks == 409
        assert got.total_tokens == 409 * 1056
        assert got.is_hybrid is True
        assert got.mamba_cache_mode == "align"

    def test_a_miss_probes_and_writes_back(self, tmp_path, monkeypatch):
        model = _write_checkpoint(tmp_path / "model", total_size=1000)
        cache = tmp_path / "kv.json"
        monkeypatch.setattr(
            "srl.cost.rollout.kv_probe._run_probe",
            lambda *a, **k: {
                "num_gpu_blocks": 777,
                "block_size": 528,
                "is_hybrid": True,
                "mamba_cache_mode": "align",
            },
        )
        first = probe_kv_capacity(model, cache_path=cache)
        assert first.source == "probe"
        assert first.is_hybrid is True
        assert first.mamba_cache_mode == "align"

        monkeypatch.setattr(
            "srl.cost.rollout.kv_probe._run_probe",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("re-probed")),
        )
        second = probe_kv_capacity(model, cache_path=cache)
        assert second.source == "cache"
        assert second.num_gpu_blocks == first.num_gpu_blocks
        assert second.is_hybrid is True
        assert second.mamba_cache_mode == "align"

    def test_a_probe_reporting_mode_all_is_refused(self, tmp_path, monkeypatch):
        """vLLM's `all` caches a mamba state at every block boundary, which the
        simulator does not model."""
        model = _write_checkpoint(tmp_path / "model", total_size=1000)
        cache = tmp_path / "kv.json"
        monkeypatch.setattr(
            "srl.cost.rollout.kv_probe._run_probe",
            lambda *a, **k: {
                "num_gpu_blocks": 777,
                "block_size": 528,
                "is_hybrid": True,
                "mamba_cache_mode": "all",
            },
        )
        with pytest.raises(ValueError, match="not modelled"):
            probe_kv_capacity(model, cache_path=cache)
        assert not cache.exists()

    @pytest.mark.parametrize(
        "contents",
        [
            pytest.param('{"schema": 1, "entries": {"k": {}}}', id="stale-schema-1"),
            pytest.param('{"schema": 2, "entries": {"k": {}}}', id="stale-schema-2"),
            pytest.param("{ not json", id="corrupt"),
        ],
    )
    def test_an_unusable_cache_re_probes_rather_than_failing(
        self, tmp_path, monkeypatch, contents: str
    ):
        """A capacity is cheap to re-measure and expensive to get silently wrong."""
        model = _write_checkpoint(tmp_path / "model", total_size=1000)
        cache = tmp_path / "kv.json"
        cache.write_text(contents)
        monkeypatch.setattr(
            "srl.cost.rollout.kv_probe._run_probe",
            lambda *a, **k: {"num_gpu_blocks": 5, "block_size": 16},
        )
        assert probe_kv_capacity(model, cache_path=cache).source == "probe"

    def test_a_failed_probe_raises_rather_than_estimating(self, tmp_path, monkeypatch):
        """A wrong capacity rescales every occupancy number without failing."""
        model = _write_checkpoint(tmp_path / "model", total_size=1000)
        monkeypatch.setattr(
            "srl.cost.rollout.kv_probe._run_probe",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("engine died")),
        )
        with pytest.raises(RuntimeError, match="engine died"):
            probe_kv_capacity(model, cache_path=tmp_path / "kv.json")


class TestFallbackArithmetic:
    """The `probe: false` path. Still guarded, because it is still wrong-able."""

    def test_refuses_without_a_weight_footprint(self):
        """The largest subtraction in the budget must never be defaulted."""
        geometry = KvCacheGeometry(num_layers=10, num_kv_heads=2, head_dim=256, dtype_bytes=2)
        with pytest.raises(ValueError, match="weight_bytes_total or parameter_count"):
            kv_blocks_from_memory(
                geometry, gpu_memory_mib=H20_MIB, gpu_memory_utilization=0.9
            )

    def test_checkpoint_weights_win_over_a_configured_count(self):
        """A stale `parameter_count` from another model must not bite."""
        geometry = KvCacheGeometry(num_layers=10, num_kv_heads=2, head_dim=256, dtype_bytes=2)
        shared = dict(
            gpu_memory_mib=H20_MIB, gpu_memory_utilization=0.9, block_size=16, tp_size=1
        )
        weights = int(66.97 * 1024**3)
        assert kv_blocks_from_memory(
            geometry, weight_bytes_total=weights, **shared
        ) == kv_blocks_from_memory(
            geometry,
            parameter_count=8_190_735_360,  # Qwen3-8B: the original bug
            weight_bytes_total=weights,
            **shared,
        )

    def test_reads_weight_size_from_the_safetensors_index(self, tmp_path):
        model = _write_checkpoint(tmp_path / "m", total_size=71_900_000_000)
        assert parameter_bytes_from_checkpoint(model) == 71_900_000_000

    def test_returns_none_without_an_index(self, tmp_path):
        (tmp_path / "config.json").write_text("{}")
        assert parameter_bytes_from_checkpoint(tmp_path) is None


_QWEN35_9B = {
    "num_hidden_layers": 32,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "hidden_size": 2048,
    "full_attention_interval": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "mamba_ssm_dtype": "float32",
    "torch_dtype": "bfloat16",
}


class TestHybridGeometry:
    def test_parses_linear_layers_and_state_bytes(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps(_QWEN35_9B))
        g = KvCacheGeometry.from_hf_config(tmp_path)
        assert g.num_layers == 8
        assert g.num_linear_layers == 24
        assert g.is_hybrid
        # 32 v-heads * 128 * 128 * 4 bytes + conv (2*16*128 + 32*128) * 3 * 2 bytes
        assert g.linear_state_page_bytes(tp_size=1) == 32 * 128 * 128 * 4 + (2 * 16 * 128 + 32 * 128) * 3 * 2

    def test_unified_block_size_matches_the_measured_page(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps(_QWEN35_9B))
        g = KvCacheGeometry.from_hf_config(tmp_path)
        assert g.unified_block_size(16, tp_size=1) == 528

    def test_a_dense_model_has_no_linear_group(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps({
            "num_hidden_layers": 32, "num_attention_heads": 32,
            "num_key_value_heads": 8, "hidden_size": 4096,
        }))
        g = KvCacheGeometry.from_hf_config(tmp_path)
        assert not g.is_hybrid
        assert g.unified_block_size(16) == 16

    def test_bytes_per_block_charges_the_larger_layer_group(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps(_QWEN35_9B))
        g = KvCacheGeometry.from_hf_config(tmp_path)
        # 528-token unified block * 4096 B per token * max(8 full, 24 linear) layers.
        assert g.bytes_per_block(16, tp_size=1) == 528 * 4096 * 24

    def test_layer_types_take_precedence_over_interval(self, tmp_path):
        config = {
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "hidden_size": 256,
            "full_attention_interval": 2,
            "layer_types": [
                "linear_attention",
                "full_attention",
                "linear_attention",
                "full_attention",
            ],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        g = KvCacheGeometry.from_hf_config(tmp_path)
        assert g.num_layers == 2
        assert g.num_linear_layers == 2


class TestKvCacheLayout:
    def test_a_dense_layout_has_no_mamba_cache(self):
        layout = KvCacheLayout(num_blocks=10, block_size=16)
        assert layout.mamba_cache_mode == "off"

    def test_a_linear_state_exposes_its_mode(self):
        layout = KvCacheLayout(
            num_blocks=10,
            block_size=528,
            linear_state=LinearStateSpec(mode="align"),
        )
        assert layout.mamba_cache_mode == "align"


class TestHybridLayerCount:
    """Only full-attention layers hold a KV cache. The rest hold mamba state."""

    def test_qwen35_counts_ten_of_forty(self, tmp_path):
        config = {
            "text_config": {
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "hidden_size": 2048,
                "full_attention_interval": 4,
            }
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        geometry = KvCacheGeometry.from_hf_config(tmp_path)
        assert geometry.num_layers == 10
        assert geometry.num_kv_heads == 2
        assert geometry.head_dim == 256

    def test_a_dense_model_counts_every_layer(self, tmp_path):
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "num_hidden_layers": 32,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                    "hidden_size": 4096,
                }
            )
        )
        assert KvCacheGeometry.from_hf_config(tmp_path).num_layers == 32


class TestSimulatorCapacityWiring:
    """The simulator must be sized with the page the engine reported, not the one we asked for.

    A hybrid model pads its mamba pages to the attention page, so vLLM can answer
    a request for 16-token blocks with 528-token ones. Keeping the block count but
    the configured page understates the cache by 33x on this model.
    """

    def test_the_probe_page_size_replaces_the_configured_one(self, monkeypatch):
        from omegaconf import OmegaConf

        from srl.cli import main as cli
        from srl.cost.rollout.kv_probe import KvCapacity

        monkeypatch.setattr(
            cli,
            "probe_kv_capacity",
            lambda *a, **k: KvCapacity(
                num_gpu_blocks=8166,
                block_size=528,
                total_tokens=8166 * 528,
                source="probe",
                is_hybrid=True,
                mamba_cache_mode="align",
            ),
        )
        rollout = OmegaConf.create(
            {
                "kv_blocks": 100_000,
                "block_size": 16,
                "kv_cache_sizing": {"model_path": "/nonexistent", "probe": True},
            }
        )
        layout = cli.resolve_kv_blocks(rollout)
        assert (layout.num_blocks, layout.block_size, layout.mamba_cache_mode) == (
            8166,
            528,
            "align",
        )
        assert layout.num_blocks * layout.block_size == 4_311_648

    def test_the_literal_path_keeps_the_configured_page(self):
        from omegaconf import OmegaConf

        from srl.cli import main as cli

        rollout = OmegaConf.create({"kv_blocks": 4096, "block_size": 64})
        layout = cli.resolve_kv_blocks(rollout)
        assert (layout.num_blocks, layout.block_size, layout.mamba_cache_mode) == (4096, 64, "off")


class TestModeResolution:
    def _rollout(self, **extra):
        from omegaconf import OmegaConf

        base = {"kv_blocks": 4096, "block_size": 16}
        base.update(extra)
        return OmegaConf.create(base)

    def test_auto_is_off_without_model_information(self):
        from srl.cli import main as cli

        layout = cli.resolve_kv_blocks(self._rollout(mamba_cache_mode="auto"))
        assert layout.mamba_cache_mode == "off"
        assert layout.block_size == 16

    def test_auto_is_align_for_a_hybrid_probe_with_prefix_caching(self, monkeypatch):
        from srl.cli import main as cli
        from srl.cost.rollout.kv_probe import KvCapacity

        monkeypatch.setattr(
            cli,
            "probe_kv_capacity",
            lambda *a, **k: KvCapacity(
                num_gpu_blocks=8166,
                block_size=528,
                total_tokens=8166 * 528,
                source="probe",
                is_hybrid=True,
                mamba_cache_mode="align",
            ),
        )
        layout = cli.resolve_kv_blocks(
            self._rollout(
                kv_cache_sizing={"model_path": "/x", "probe": True},
                enable_prefix_caching=True,
            )
        )
        assert (layout.num_blocks, layout.block_size, layout.mamba_cache_mode) == (
            8166,
            528,
            "align",
        )

    def test_auto_is_none_for_a_hybrid_probe_without_prefix_caching(self, monkeypatch):
        from srl.cli import main as cli
        from srl.cost.rollout.kv_probe import KvCapacity

        monkeypatch.setattr(
            cli,
            "probe_kv_capacity",
            lambda *a, **k: KvCapacity(
                num_gpu_blocks=8166,
                block_size=528,
                total_tokens=8166 * 528,
                source="probe",
                is_hybrid=True,
                mamba_cache_mode="align",
            ),
        )
        layout = cli.resolve_kv_blocks(
            self._rollout(
                kv_cache_sizing={"model_path": "/x", "probe": True},
                enable_prefix_caching=False,
            )
        )
        assert layout.mamba_cache_mode == "none"

    def test_an_explicit_mode_on_a_dense_model_raises(self, monkeypatch):
        from srl.cli import main as cli
        from srl.cost.rollout.kv_probe import KvCapacity

        monkeypatch.setattr(
            cli,
            "probe_kv_capacity",
            lambda *a, **k: KvCapacity(
                num_gpu_blocks=31279,
                block_size=16,
                total_tokens=31279 * 16,
                source="probe",
                is_hybrid=False,
                mamba_cache_mode="none",
            ),
        )
        with pytest.raises(ValueError, match="hybrid"):
            cli.resolve_kv_blocks(
                self._rollout(
                    kv_cache_sizing={"model_path": "/x", "probe": True},
                    mamba_cache_mode="align",
                )
            )

    def test_a_probe_reporting_mode_all_raises(self, monkeypatch):
        from srl.cli import main as cli
        from srl.cost.rollout.kv_probe import KvCapacity

        monkeypatch.setattr(
            cli,
            "probe_kv_capacity",
            lambda *a, **k: KvCapacity(
                num_gpu_blocks=8166,
                block_size=528,
                total_tokens=8166 * 528,
                source="probe",
                is_hybrid=True,
                mamba_cache_mode="all",
            ),
        )
        with pytest.raises(ValueError, match="not modelled"):
            cli.resolve_kv_blocks(
                self._rollout(kv_cache_sizing={"model_path": "/x", "probe": True})
            )

    def test_align_without_prefix_caching_raises(self):
        from srl.cli import main as cli

        with pytest.raises(ValueError, match="enable_prefix_caching"):
            cli.resolve_kv_blocks(
                self._rollout(mamba_cache_mode="align", enable_prefix_caching=False)
            )

    def test_an_unknown_mode_raises(self):
        from srl.cli import main as cli

        with pytest.raises(ValueError, match="auto\\|off\\|none\\|align"):
            cli.resolve_kv_blocks(self._rollout(mamba_cache_mode="bogus"))

    def test_an_explicit_literal_mode_is_kept(self):
        from srl.cli import main as cli

        layout = cli.resolve_kv_blocks(self._rollout(mamba_cache_mode="align"))
        assert (layout.num_blocks, layout.block_size, layout.mamba_cache_mode) == (
            4096,
            16,
            "align",
        )

    def test_fallback_uses_the_unified_page_and_hybrid_mode(self, tmp_path):
        from srl.cli import main as cli

        (tmp_path / "config.json").write_text(json.dumps(_QWEN35_9B))
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 10**9}})
        )
        layout = cli.resolve_kv_blocks(
            self._rollout(
                kv_cache_sizing={"model_path": str(tmp_path), "probe": False},
                enable_prefix_caching=True,
            )
        )
        assert layout.block_size == 528
        assert layout.mamba_cache_mode == "align"
        assert layout.num_blocks > 0
