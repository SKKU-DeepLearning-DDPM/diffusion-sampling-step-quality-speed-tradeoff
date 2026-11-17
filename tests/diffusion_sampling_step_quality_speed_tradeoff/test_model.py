import torch

from diffusion_sampling_step_quality_speed_tradeoff.model import UNet, count_parameters


def test_output_shape_matches_input():
    model = UNet()
    x = torch.randn(3, 1, 28, 28)
    assert model(x, torch.tensor([0, 500, 999])).shape == x.shape


def test_parameter_count_close_to_proposal():
    assert 2.0e6 <= count_parameters(UNet()) <= 2.08e6
