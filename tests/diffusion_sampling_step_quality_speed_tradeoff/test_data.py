import torch

from diffusion_sampling_step_quality_speed_tradeoff.data import (
    split_indices,
    to_model_range,
    to_uint8,
)


def test_range_round_trip():
    imgs = torch.arange(256, dtype=torch.uint8).repeat(4)[: 28 * 28].view(1, 28, 28)
    x = to_model_range(imgs)
    assert x.shape == (1, 1, 28, 28)
    assert x.min() >= -1 and x.max() <= 1
    torch.testing.assert_close(to_uint8(x), imgs)


def test_split_is_disjoint_complete_and_fixed():
    train, val = split_indices(60000)
    assert len(train) == 55000 and len(val) == 5000
    assert len(set(train.tolist()) | set(val.tolist())) == 60000
    _train2, val2 = split_indices(60000)
    assert torch.equal(val, val2)
