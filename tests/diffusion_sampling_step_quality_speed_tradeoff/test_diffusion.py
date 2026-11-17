import torch

from diffusion_sampling_step_quality_speed_tradeoff.diffusion import ddpm_loss, q_sample
from diffusion_sampling_step_quality_speed_tradeoff.model import UNet
from diffusion_sampling_step_quality_speed_tradeoff.schedule import make_schedule


def test_q_sample_formula():
    s = make_schedule("linear")
    x0, noise = torch.randn(2, 1, 28, 28), torch.randn(2, 1, 28, 28)
    t = torch.tensor([0, 999])
    xt = q_sample(s, x0, t, noise)
    a = s.alphas_cumprod
    expected0 = a[0].sqrt() * x0[0] + (1 - a[0]).sqrt() * noise[0]
    expected1 = a[999].sqrt() * x0[1] + (1 - a[999]).sqrt() * noise[1]
    torch.testing.assert_close(xt[0], expected0)
    torch.testing.assert_close(xt[1], expected1)


def test_loss_is_scalar_and_reproducible_with_generator():
    torch.manual_seed(0)
    model = UNet().eval()
    s = make_schedule("cosine")
    x0 = torch.rand(4, 1, 28, 28) * 2 - 1
    l1 = ddpm_loss(model, s, x0, torch.Generator().manual_seed(3))
    l2 = ddpm_loss(model, s, x0, torch.Generator().manual_seed(3))
    assert l1.ndim == 0
    torch.testing.assert_close(l1, l2)
