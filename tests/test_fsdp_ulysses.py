"""Unit tests for the Ulysses reshaping and decoder-layer lookup.

The collectives themselves need a GPU; the shape algebra and the model-tree walk
are testable without one.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from srl.profiler.adapters.fsdp.launch import decoder_layers
from srl.profiler.adapters.fsdp.ulysses import _split_heads


class _Block(nn.Module):
    pass


class TestSplitHeads:
    def test_splits_the_head_dimension_into_degree_sized_chunks(self):
        tensor = torch.zeros(2, 8, 16, 4)
        split = _split_heads(tensor, sp=4)
        assert tuple(split.shape) == (4, 2, 8, 4, 4)

    def test_rejects_a_degree_that_does_not_divide_the_heads(self):
        with pytest.raises(ValueError, match="Cannot split"):
            _split_heads(torch.zeros(1, 8, 4, 4), sp=3)

    def test_grouped_query_heads_survive_the_split(self):
        """A 4:1 GQA ratio at sp=4 leaves one key/value head per rank and four query heads."""
        query = _split_heads(torch.zeros(1, 8, 16, 4), sp=4)
        key = _split_heads(torch.zeros(1, 8, 4, 4), sp=4)
        assert query.shape[3] == 4
        assert key.shape[3] == 1


class TestUlyssesAttentionLayout:
    """The wrapper must speak the HF attention interface's `(b, h, s, d)` -> `(b, s, h, d)`."""

    def test_returns_the_slice_layout_the_model_body_reshapes(self, monkeypatch):
        # A 24-query-head, 4-KV-head model at sp=4 is the Qwen3.5-27B geometry: h/sp = 6,
        # which sp does not divide, so a transposed return would fail to reshape.
        import torch.distributed as dist
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        from srl.profiler.adapters.fsdp import ulysses

        calls = {}

        def fake_attention(module, query, key, value, attention_mask=None, **kwargs):
            # HF's interface receives `(b, h, s, d)` and returns `(b, s, h, d)`.
            calls["query_shape"] = tuple(query.shape)
            batch, _, _, dim = value.shape
            return torch.zeros(batch, 2048, 6, dim), None

        ALL_ATTENTION_FUNCTIONS.register("fake_attn", fake_attention)
        group = SimpleNamespace()
        ulysses.enable_attention(group, sp=4, implementation="fake_attn", packing="bshd")
        wrapped = ALL_ATTENTION_FUNCTIONS.get_interface("fake_attn", None)

        class _IdentityAllToAll:
            @staticmethod
            def apply(tensor, _group):
                return tensor

        monkeypatch.setattr(ulysses, "_AllToAll", _IdentityAllToAll)
        monkeypatch.setattr(dist, "all_gather", lambda *a, **k: None)
        query = torch.zeros(1, 24, 512, 256)
        output, weights = wrapped(None, query, query[:, :4], query[:, :4], None)
        assert calls["query_shape"] == (1, 6, 2048, 256)
        assert tuple(output.shape) == (1, 512, 24, 256)
        assert weights is None


class TestDecoderLayers:
    def test_walks_a_text_only_model(self):
        model = nn.Module()
        model.model = nn.Module()
        model.model.layers = nn.ModuleList([_Block(), _Block()])
        assert len(decoder_layers(model)) == 2

    def test_walks_a_multimodal_model(self):
        model = nn.Module()
        model.model = nn.Module()
        model.model.visual = nn.Module()
        model.model.language_model = nn.Module()
        model.model.language_model.layers = nn.ModuleList([_Block()])
        assert len(decoder_layers(model)) == 1

    def test_rejects_a_tree_without_a_block_list(self):
        model = nn.Module()
        model.model = nn.Module()
        with pytest.raises(ValueError, match="decoder block list"):
            decoder_layers(model)


class TestLocalLossForward:
    """The loss must run on this rank's tokens, with the trainer's fused head."""

    @staticmethod
    def _model(vocab_size: int = 8, hidden: int = 4):
        class _Backbone(nn.Module):
            def forward(self, input_ids=None, attention_mask=None, position_ids=None, use_cache=False):
                return SimpleNamespace(last_hidden_state=torch.zeros(*input_ids.shape, hidden))

        model = nn.Module()
        model.model = _Backbone()
        model.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        return model

    @pytest.fixture
    def group(self):
        import torch.distributed as dist

        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                init_method="tcp://127.0.0.1:29531",
                rank=0,
                world_size=1,
            )
        yield dist.group.WORLD
        if dist.is_initialized():
            dist.destroy_process_group()

    def test_never_gathers_hidden_states(self, group, monkeypatch):
        """verl gathers per-token log-probs, not hidden states; a gather here would be sp x the head."""
        import torch.distributed as dist

        from srl.profiler.adapters.fsdp.ulysses import enable_local_loss

        def _forbidden(*args, **kwargs):
            raise AssertionError("the local-loss path must not all-gather hidden states")

        monkeypatch.setattr(dist, "all_gather", _forbidden)
        model = self._model()
        enable_local_loss(model, group, sp=1, chunk_tokens=2)
        out = model(
            input_ids=torch.zeros(1, 6, dtype=torch.long),
            labels=torch.zeros(1, 6, dtype=torch.long),
            position_ids=torch.arange(6).unsqueeze(0),
        )
        assert torch.isfinite(out.loss)

    def test_backward_reaches_the_output_head(self, group):
        """The fused projection is the training path, so its weight must receive gradients."""
        from srl.profiler.adapters.fsdp.ulysses import enable_local_loss

        model = self._model()
        enable_local_loss(model, group, sp=1, chunk_tokens=2)
        out = model(
            input_ids=torch.zeros(1, 6, dtype=torch.long),
            labels=torch.zeros(1, 6, dtype=torch.long),
            position_ids=torch.arange(6).unsqueeze(0),
        )
        out.loss.backward()
        assert model.lm_head.weight.grad is not None
        assert torch.isfinite(model.lm_head.weight.grad).all()
