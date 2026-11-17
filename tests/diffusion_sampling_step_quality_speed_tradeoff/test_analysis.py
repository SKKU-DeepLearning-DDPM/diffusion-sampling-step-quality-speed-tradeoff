import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
import torch

from diffusion_sampling_step_quality_speed_tradeoff.analysis import (
    aggregate,
    analyze,
    degradation_point,
    relative_fid,
    seed_count_notes,
    seed_passes,
    select_clip_variant,
    select_latest_epoch,
)
from diffusion_sampling_step_quality_speed_tradeoff.classifier import FashionClassifier
from diffusion_sampling_step_quality_speed_tradeoff.sweep import (
    append_result,
    conditions,
)


def _results(fids: dict[tuple[str, int], float], spacing: str = "ddim") -> pd.DataFrame:
    rows = []
    for (sampler, steps), f in fids.items():
        sp = "full" if sampler == "ddpm" else ("ddim" if steps == 1000 else spacing)
        for seed, d in enumerate([-0.1, 0.0, 0.1]):
            rows.append(
                {
                    "schedule": "linear",
                    "sampler": sampler,
                    "spacing": sp,
                    "clip_x0": True,
                    "steps": steps,
                    "nfe": steps,
                    "seed": seed,
                    "fid_inception": f + d,
                    "kid_inception_mean": 0.0,
                    "fid_classifier": f,
                    "kid_classifier_mean": 0.0,
                    "time_per_image_ms": float(steps),
                }
            )
    return pd.DataFrame(rows)


def test_degradation_point_picks_smallest_passing_steps():
    agg = aggregate(_results({("ddpm", 1000): 10.0, ("ddim", 1000): 10.5, ("ddim", 100): 10.9,
                              ("ddim", 50): 11.2, ("ddim", 10): 30.0}))  # fmt: skip
    r = degradation_point(agg, "linear", "ddim", "fid_inception", 1.1)
    assert r["threshold"] == pytest.approx(11.0)
    assert r["min_steps"] == 100
    assert r["speedup"] == pytest.approx(10.0)
    assert r["all_larger_pass"] is True


def test_degradation_point_none_when_nothing_passes():
    agg = aggregate(_results({("ddpm", 1000): 10.0, ("ddim", 10): 30.0}))
    assert degradation_point(agg, "linear")["min_steps"] is None


def test_relative_fid_vs_ddim1000_normalizes():
    agg = aggregate(
        _results({("ddpm", 1000): 10.0, ("ddim", 1000): 5.0, ("ddim", 10): 15.0})
    )
    rel, _ = relative_fid(agg, "ddim1000")
    assert rel.loc[1000, "linear/ddim"] == pytest.approx(1.0)
    assert rel.loc[10, "linear/ddim"] == pytest.approx(3.0)
    assert rel.loc[1000, "ddim_paper_cifar10"] == pytest.approx(1.0)


def test_spacings_are_separate_curves_sharing_the_S1000_row():
    ddim = _results({("ddpm", 1000): 10.0, ("ddim", 1000): 10.0, ("ddim", 10): 30.0})
    iddpm = _results({("ddim", 10): 10.5}, spacing="iddpm")
    agg = aggregate(pd.concat([ddim, iddpm]))
    assert degradation_point(agg, "linear", "ddim")["min_steps"] == 1000
    r = degradation_point(agg, "linear", "iddpm")
    assert r["min_steps"] == 10
    assert set(r["per_steps"]) == {10, 1000}
    rel, _ = relative_fid(agg, "ddim1000")
    assert rel.loc[10, "linear/ddim"] == pytest.approx(3.0)
    assert rel.loc[10, "linear/iddpm"] == pytest.approx(1.05)


def test_relative_fid_vs_ddpm1000_uses_paper_sigma_hat():
    agg = aggregate(_results({("ddpm", 1000): 10.0, ("ddim", 10): 15.0}))
    rel, notes = relative_fid(agg, "ddpm1000")
    assert rel.loc[10, "linear/ddim"] == pytest.approx(1.5)
    assert rel.loc[1000, "ddim_paper_cifar10"] == pytest.approx(4.04 / 3.17)
    assert notes == []


def test_partial_results_are_skipped_with_notes_not_errors():
    # iddpm run without any S=1000 or DDPM row
    agg = aggregate(_results({("ddim", 10): 15.0}, spacing="iddpm"))
    r = degradation_point(agg, "linear", "iddpm")
    assert r["min_steps"] is None and "missing" in r
    rel, notes = relative_fid(agg, "ddim1000")
    assert "linear/iddpm" not in rel.columns
    assert notes == ["linear/iddpm: no ddim1000 row, skipped"]


def test_seed_passes_pairs_seeds_and_falls_back_to_ddpm_mean():
    results = _results({("ddpm", 1000): 10.0, ("ddim", 10): 10.9})
    # ddpm seeds: 9.9, 10.0, 10.1 ; ddim seeds: 10.8, 10.9, 11.0
    # thresholds 10.89, 11.0, 11.11 -> seeds 0, 1, 2 pass
    assert seed_passes(results, "linear", "ddim", 10, "fid_inception", 1.1) == "3/3"
    only_seed0 = results[(results["sampler"] == "ddim") | (results["seed"] == 0)]
    # unpaired seeds 1, 2 compare with the DDPM mean 9.9 -> threshold 10.89
    assert seed_passes(only_seed0, "linear", "ddim", 10, "fid_inception", 1.1) == "1/3"


def test_degradation_point_reports_seed_passes():
    results = _results({("ddpm", 1000): 10.0, ("ddim", 10): 10.9})
    r = degradation_point(aggregate(results), "linear", results=results)
    assert r["seeds_passing"] == {10: "3/3"}


def test_seed_count_notes_flag_single_seed_conditions():
    results = _results({("ddpm", 1000): 10.0, ("ddim", 10): 10.9})
    results = results[(results["sampler"] == "ddim") | (results["seed"] == 0)]
    notes = seed_count_notes(aggregate(results))
    assert len(notes) == 1 and "ddpm" in notes[0] and "std is NaN" in notes[0]


def test_select_clip_variant_keeps_one_baseline():
    clipped = _results({("ddpm", 1000): 10.0, ("ddim", 10): 11.0})
    unclipped = _results({("ddpm", 1000): 20.0}).assign(clip_x0=False)
    both = pd.concat([clipped, unclipped])
    kept, notes = select_clip_variant(both, ddpm_clip=True, ddim_clip=True)
    assert degradation_point(aggregate(kept), "linear")["ddpm_1000"] == pytest.approx(
        10.0
    )
    expected = (
        "DDPM runs with clip_x0=True are analyzed; 3 DDPM row(s) with "
        "clip_x0=False excluded"
    )
    assert notes == [expected]
    kept, _ = select_clip_variant(both, ddpm_clip=False, ddim_clip=True)
    assert degradation_point(aggregate(kept), "linear")["ddpm_1000"] == pytest.approx(
        20.0
    )


def test_select_latest_epoch_per_schedule():
    linear = _results({("ddpm", 1000): 10.0}).assign(ckpt_epoch=30)
    linear_new = _results({("ddpm", 1000): 8.0}).assign(ckpt_epoch=50)
    cosine = _results({("ddpm", 1000): 9.0}).assign(schedule="cosine", ckpt_epoch=30)
    kept, notes = select_latest_epoch(pd.concat([linear, linear_new, cosine]))
    assert set(zip(kept["schedule"], kept["ckpt_epoch"])) == {
        ("linear", 50),
        ("cosine", 30),
    }
    assert notes == [
        "linear: using checkpoint epoch 50; 3 row(s) of older epochs excluded"
    ]


def test_select_clip_variant_keeps_one_ddim_curve():
    clipped = _results({("ddpm", 1000): 10.0, ("ddim", 1000): 10.0, ("ddim", 10): 10.5})
    unclipped = _results({("ddim", 1000): 200.0, ("ddim", 10): 30.0}).assign(
        clip_x0=False
    )
    both = pd.concat([clipped, unclipped])
    kept, notes = select_clip_variant(both, ddpm_clip=True, ddim_clip=True)
    assert set(kept[kept.sampler == "ddim"].fid_classifier) == {10.0, 10.5}
    expected = (
        "DDIM runs with clip_x0=True are analyzed; 6 DDIM row(s) with "
        "clip_x0=False excluded"
    )
    assert notes == [expected]
    kept, _ = select_clip_variant(both, ddpm_clip=True, ddim_clip=False)
    assert set(kept[kept.sampler == "ddim"].fid_classifier) == {200.0, 30.0}
    assert set(kept[kept.sampler == "ddpm"].fid_classifier) == {10.0}


def test_speedup_uses_the_median_time_over_seeds():
    results = _results({("ddpm", 1000): 10.0, ("ddim", 10): 10.5})
    slow = (results["steps"] == 10) & (results["seed"] == 2)
    results.loc[slow, "time_per_image_ms"] = 100.0  # one seed under background load
    out = degradation_point(aggregate(results), "linear")
    assert out["min_steps"] == 10
    assert out["speedup"] == pytest.approx(1000 / 10)


def test_analyze_end_to_end(tmp_path):
    """results.csv + sample files + classifier -> every analysis output."""
    rng = np.random.default_rng(0)
    fid = {("ddpm", 1000): 10.0, ("ddim", 1000): 10.2, ("ddim", 10): 10.5}
    conds = conditions("linear", [1000, 10], [0, 1, 2], 1000)
    for c in conds:
        path = c.sample_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, images=rng.integers(0, 256, (16, 28, 28), np.uint8))
        f = fid[(c.sampler, c.steps)]
        append_result(
            tmp_path / "results.csv",
            {**asdict(c), "nfe": c.steps, "n": 16, "ckpt_epoch": 30, "device": "cpu",
             "classifier_sha256": "a" * 64, "total_time_s": 1.0,
             "time_per_image_ms": float(c.steps), "fid_inception": f,
             "kid_inception_mean": 0.01, "kid_inception_std": 0.0,
             "fid_classifier": f, "kid_classifier_mean": 0.01,
             "kid_classifier_std": 0.0},
        )  # fmt: skip
    torch.save(FashionClassifier().state_dict(), tmp_path / "classifier.pt")

    out = analyze(tmp_path, tmp_path / "classifier.pt", torch.device("cpu"))

    rq = json.loads((out / "rq.json").read_text())
    entry = rq["fid_inception"][0]
    assert (entry["schedule"], entry["spacing"], entry["min_steps"]) == (
        "linear",
        "ddim",
        10,
    )
    assert entry["seeds_passing"] == {"10": "3/3", "1000": "3/3"}
    assert entry["speedup"] == pytest.approx(100.0)
    for name in ["summary.csv", "relative_fid_vs_ddim1000.csv",
                 "relative_fid_vs_ddpm1000.csv", "quality_vs_nfe.png",
                 "quality_vs_time.png", "samples_linear.png", "notes.txt"]:  # fmt: skip
        assert (out / name).exists(), name
    assert len(list(out.glob("failures_*.png"))) == 3
