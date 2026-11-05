"""Unit tests for the Ulysses reshaping and decoder-layer lookup.

The collectives themselves need a GPU; the shape algebra and the model-tree walk
are testable without one.
"""

from __future__ import annotations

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
