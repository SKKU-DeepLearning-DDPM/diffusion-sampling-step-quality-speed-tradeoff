from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from diffusion_sampling_step_quality_speed_tradeoff.schedule import make_schedule
from diffusion_sampling_step_quality_speed_tradeoff.sweep import (
    Condition,
    append_result,
    conditions,
    done_keys,
    generate,
    run_sweep,
)

SHA = "a" * 64


def _row(**kw):
    row = dict.fromkeys(
        ["nfe", "total_time_s", "time_per_image_ms", "fid_inception",
         "kid_inception_mean", "kid_inception_std", "fid_classifier",
         "kid_classifier_mean", "kid_classifier_std"], 0
    )  # fmt: skip
    row.update(
        schedule="linear",
        sampler="ddim",
        spacing="ddim",
        clip_x0=False,
        steps=10,
        seed=0,
        n=5000,
        ckpt_epoch=30,
        device="mps",
        classifier_sha256=SHA,
    )
    row.update(kw)
    return row


def test_conditions_include_ddpm_baseline_per_seed():
    conds = conditions("cosine", [100, 10], [0, 1], 1000)
    assert [(c.sampler, c.steps) for c in conds[:2]] == [("ddpm", 1000)] * 2
    assert len(conds) == 6


KEY = ("linear", "ddim", "ddim", False, 10, 0)


def test_done_keys_skips_matching_runs(tmp_path):
    csv_path = tmp_path / "results.csv"
    assert done_keys(csv_path, 5000, "mps", SHA) == set()
    append_result(csv_path, _row())
    assert done_keys(csv_path, 5000, "mps", SHA) == {(KEY, 30)}


def test_done_keys_records_epoch_so_further_training_reruns(tmp_path):
    csv_path = tmp_path / "results.csv"
    append_result(csv_path, _row(ckpt_epoch=30))
    done = done_keys(csv_path, 5000, "mps", SHA)
    assert (KEY, 30) in done and (KEY, 50) not in done


@pytest.mark.parametrize(
    "n,device,sha", [(1000, "mps", SHA), (5000, "cpu", SHA), (5000, "mps", "b" * 64)]
)
def test_done_keys_rejects_runs_with_other_settings(tmp_path, n, device, sha):
    csv_path = tmp_path / "results.csv"
    append_result(csv_path, _row())
    with pytest.raises(ValueError, match="averaged together"):
        done_keys(csv_path, n, device, sha)


def test_conditions_share_the_full_length_ddim_run_across_spacings():
    conds = conditions("linear", [1000, 10], [0], 1000, spacing="iddpm")
    assert [(c.sampler, c.spacing, c.clip_x0, c.steps) for c in conds] == [
        ("ddpm", "full", True, 1000),
        ("ddim", "ddim", True, 1000),
        ("ddim", "iddpm", True, 10),
    ]
    assert conds[2].sample_path(Path("runs")).name == "ddim_iddpm_clip_S10_seed0.npz"


def test_run_sweep_rejects_invalid_steps_before_sampling(tmp_path):
    conds = conditions("linear", [10, 30], [0], 1000, spacing="ddim")

    def model(x, t):
        raise AssertionError("sampling must not start")

    with pytest.raises(ValueError, match="not divisible"):
        run_sweep(model, make_schedule("linear"), conds, tmp_path,
                  tmp_path / "clf.pt", tmp_path / "ref.npz", torch.device("cpu"),
                  ckpt_epoch=30)  # fmt: skip


def test_ddpm_clip_variants_are_separate_runs():
    clip = conditions("linear", [], [0], 1000)[0]
    noclip = conditions("linear", [], [0], 1000, ddpm_clip=False)[0]
    assert clip.key != noclip.key
    assert clip.sample_path(Path("r")).name == "ddpm_full_clip_S1000_seed0.npz"
    assert noclip.sample_path(Path("r")).name == "ddpm_full_S1000_seed0.npz"


def test_ddim_clip_variants_are_separate_runs():
    clip = conditions("linear", [10], [0], 1000, include_ddpm=False)[0]
    noclip = conditions("linear", [10], [0], 1000, include_ddpm=False,
                        ddim_clip=False)[0]  # fmt: skip
    assert (clip.clip_x0, noclip.clip_x0) == (True, False)
    assert clip.key != noclip.key
    assert clip.sample_path(Path("r")).name == "ddim_ddim_clip_S10_seed0.npz"
    assert noclip.sample_path(Path("r")).name == "ddim_ddim_S10_seed0.npz"


def test_done_keys_reads_clip_flag(tmp_path):
    csv_path = tmp_path / "results.csv"
    append_result(
        csv_path, _row(sampler="ddpm", spacing="full", clip_x0=True, steps=1000)
    )
    assert done_keys(csv_path, 5000, "mps", SHA) == {
        (("linear", "ddpm", "full", True, 1000, 0), 30)
    }


def test_run_sweep_rejects_reference_from_another_classifier(tmp_path):
    clf = tmp_path / "clf.pt"
    clf.write_bytes(b"new classifier")
    np.savez(tmp_path / "ref.npz", inception=np.zeros((2, 2)),
             classifier=np.zeros((2, 2)), classifier_sha256="0" * 64)  # fmt: skip
    conds = conditions("linear", [10], [0], 1000)

    def model(x, t):
        raise AssertionError("sampling must not start")

    with pytest.raises(ValueError, match="rerun ref-stats"):
        run_sweep(model, make_schedule("linear"), conds, tmp_path, clf,
                  tmp_path / "ref.npz", torch.device("cpu"), ckpt_epoch=30)  # fmt: skip


def test_generate_is_independent_of_batch_size():
    """x_T is drawn once per condition and sliced into batches, so DDIM (deterministic)
    gives the same images whatever the batch size."""
    torch.manual_seed(0)
    net = nn.Conv2d(1, 1, 3, padding=1)

    def model(x, t):
        return net(x)

    s = make_schedule("linear")
    cond = Condition("linear", "ddim", "ddim", True, 10, 3)
    cpu = torch.device("cpu")
    a, seconds = generate(model, s, cond, n=5, batch_size=2, device=cpu)
    b, _ = generate(model, s, cond, n=5, batch_size=5, device=cpu)
    assert a.dtype == torch.uint8 and a.shape == (5, 28, 28)
    assert torch.equal(a, b)
    assert seconds > 0
