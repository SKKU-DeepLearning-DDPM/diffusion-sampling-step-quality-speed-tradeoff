import pytest

from diffusion_sampling_step_quality_speed_tradeoff.cli import (
    build_parser,
    selected_samplers,
)


@pytest.mark.parametrize(
    "flags,expected",
    [
        ([], (True, True)),
        (["--ddpm"], (True, False)),
        (["--ddim"], (False, True)),
        (["--ddpm", "--ddim"], (True, True)),
    ],
)
def test_sampler_flags(flags, expected):
    args = build_parser().parse_args(["sweep", "--schedule", "linear", *flags])
    assert selected_samplers(args.ddpm, args.ddim) == expected
