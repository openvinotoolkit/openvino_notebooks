import numpy as np
import openvino as ov
import pytest
import torch

from openhlm_helper import Prefix, run_openvino


class FakeCache:
    def __init__(self, positions):
        self.positions = positions

    def to_legacy_cache(self):
        return ((self.positions, self.positions),)


class FakeExpert(torch.nn.Module):
    def forward(self, *, position_ids, **kwargs):
        return None, FakeCache(position_ids.float())


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.paligemma_with_expert = FakeExpert()

    def embed_prefix(self, images, image_masks, tokens, token_mask):
        padding = torch.cat([torch.stack(image_masks, dim=1), token_mask], dim=1)
        return tokens, padding, torch.zeros_like(padding)

    def _prepare_attention_masks_4d(self, mask):
        return mask


def test_prefix_positions_do_not_overflow_int8():
    wrapper = Prefix(FakeModel()).eval()
    images = torch.zeros((1, 3, 3, 1, 1))
    image_masks = torch.tensor([[1, 0, 1]], dtype=torch.int32)
    tokens = torch.zeros((1, 260), dtype=torch.int64)
    token_mask = torch.ones((1, 260), dtype=torch.int32)
    token_mask[0, 10] = 0
    inputs = (images, image_masks, tokens, token_mask)
    expected = wrapper(*inputs)

    graph = ov.convert_model(wrapper, example_input=inputs)
    compiled = ov.Core().compile_model(graph, "CPU")
    actual = compiled([value.numpy() for value in inputs])

    assert expected[1][0, -1].item() > 127
    np.testing.assert_array_equal(actual[compiled.output(1)], expected[1].numpy())


def test_sampling_requires_positive_steps():
    with pytest.raises(ValueError, match="num_steps must be positive"):
        run_openvino(".", (), num_steps=0)
