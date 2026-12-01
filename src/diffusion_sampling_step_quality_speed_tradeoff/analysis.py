"""Aggregate results.csv over seeds, answer RQ1/RQ2, draw quality-speed curves and sample grids."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .classifier import load_classifier
from .data import to_model_range
from .train import TrainConfig

METRICS = [
    "fid_inception",
    "kid_inception_mean",
    "fid_classifier",
    "kid_classifier_mean",
    "time_per_image_ms",
]
GROUP = ["schedule", "sampler", "spacing", "clip_x0", "steps", "nfe"]
T = TrainConfig.T

# DDIM [2], Table 1, CIFAR-10, eta = 0: FID by number of sampling steps S.
# [2] used the quadratic sub-sequence for CIFAR-10 (Appendix D.2), i.e. --spacing quad;
# the dataset still differs, so compare relative increases only.
DDIM_PAPER_CIFAR10_FID = {10: 13.36, 20: 6.84, 50: 4.67, 100: 4.16, 1000: 4.04}
# Same table, 1000-step DDPM with sigma^2 = beta_t ("sigma-hat" row), as our DDPM.
DDPM_PAPER_CIFAR10_FID = 3.17


def aggregate(results: pd.DataFrame) -> pd.DataFrame:
    """Mean, std and seed count per (schedule, sampler, spacing, steps), plus the
    median time per image, which speed-ups use since one slow seed (background load)
    shifts the mean."""
    agg = results.groupby(GROUP)[METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["time_per_image_ms_median"] = results.groupby(GROUP)[
        "time_per_image_ms"
    ].median()
    agg["n_seeds"] = results.groupby(GROUP)["seed"].nunique()
    return agg.reset_index().sort_values(
        ["schedule", "sampler", "spacing", "steps"],
        ascending=[True, False, True, False],
    )


def ddim_spacings(agg: pd.DataFrame) -> list[str]:
    return sorted(agg.loc[agg["sampler"] == "ddim", "spacing"].unique())


def ddim_curve(agg: pd.DataFrame, schedule: str, spacing: str) -> pd.DataFrame:
    """DDIM rows of one (schedule, spacing), ascending in steps. The S = T row is
    recorded once (spacing "ddim") and shared, since every spacing gives range(T)."""
    rows = agg[(agg["schedule"] == schedule) & (agg["sampler"] == "ddim")]
    shared = (rows["spacing"] == "ddim") & (rows["steps"] == T)
    return rows[(rows["spacing"] == spacing) | shared].sort_values("steps")


def seed_passes(
    results: pd.DataFrame,
    schedule: str,
    spacing: str,
    steps: int,
    metric: str,
    ratio: float,
) -> str:
    """ "k/m": in how many of the m seeds of DDIM (schedule, spacing, steps) the metric
    is <= ratio x DDPM-1000 of the same seed (same x_T). A seed without its own DDPM
    run is compared with the DDPM mean over seeds instead."""
    rows = results[results["schedule"] == schedule]
    ddpm = rows[rows["sampler"] == "ddpm"].set_index("seed")[metric]
    spacing = "ddim" if steps == T else spacing
    ddim = rows[
        (rows["sampler"] == "ddim")
        & (rows["spacing"] == spacing)
        & (rows["steps"] == steps)
    ]
    passed = sum(
        r[metric] <= ratio * ddpm.get(r["seed"], ddpm.mean())
        for _, r in ddim.iterrows()
    )
    return f"{passed}/{len(ddim)}"


def degradation_point(
    agg: pd.DataFrame,
    schedule: str,
    spacing: str = "ddim",
    metric: str = "fid_inception",
    ratio: float = 1.1,
    results: pd.DataFrame | None = None,
) -> dict:
    """RQ1: smallest DDIM step count with mean metric <= ratio x DDPM-1000 mean, and its
    speed-up. With `results` (per-seed rows), also the per-seed pass count per step."""
    rows = agg[agg["schedule"] == schedule]
    base = rows[rows["sampler"] == "ddpm"]
    ddim = ddim_curve(agg, schedule, spacing)
    out = {
        "schedule": schedule,
        "spacing": spacing,
        "metric": metric,
        "ratio": ratio,
        "per_steps": {
            int(r.steps): float(r[f"{metric}_mean"]) for _, r in ddim.iterrows()
        },
    }
    if base.empty:
        out.update(missing="no DDPM-1000 baseline for this schedule", min_steps=None)
        return out
    base = base.iloc[0]
    threshold = ratio * base[f"{metric}_mean"]
    ok = ddim[ddim[f"{metric}_mean"] <= threshold]
    out.update(ddpm_1000=float(base[f"{metric}_mean"]), threshold=float(threshold))
    if results is not None:
        out["seeds_passing"] = {
            int(r.steps): seed_passes(
                results, schedule, spacing, int(r.steps), metric, ratio
            )
            for _, r in ddim.iterrows()
        }
    if ok.empty:
        out.update(min_steps=None, speedup=None)
        return out
    best = ok.iloc[0]
    out.update(
        min_steps=int(best["steps"]),
        min_steps_value=float(best[f"{metric}_mean"]),
        # Speed-up is the ratio of median wall-clock times over seeds; the NFE ratio
        # is the ideal one.
        speedup=float(
            base["time_per_image_ms_median"] / best["time_per_image_ms_median"]
        ),
        nfe_ratio=float(base["nfe"] / best["nfe"]),
        # A smaller S that fails while a larger one passes means the curve is not monotone.
        all_larger_pass=bool(
            (ddim[ddim["steps"] >= best["steps"]][f"{metric}_mean"] <= threshold).all()
        ),
    )
    return out


def relative_fid(
    agg: pd.DataFrame, reference: str, metric: str = "fid_inception"
) -> tuple[pd.DataFrame, list[str]]:
    """DDIM FID(S) divided by the reference FID of the same schedule, per
    (schedule, spacing), next to the same ratio from [2] (CIFAR-10, quad spacing).

    reference = "ddim1000": DDIM at S = T (how much fewer steps cost DDIM itself).
    reference = "ddpm1000": the 1000-step DDPM baseline (the RQ1 ratio).
    Returns (table, notes); a curve without its reference is skipped with a note."""
    if reference not in ("ddim1000", "ddpm1000"):
        raise ValueError(f"unknown reference {reference!r}")
    cols, notes = {}, []
    for schedule in sorted(agg["schedule"].unique()):
        rows = agg[agg["schedule"] == schedule]
        ddpm = rows.loc[rows["sampler"] == "ddpm", f"{metric}_mean"]
        for spacing in ddim_spacings(agg):
            curve = ddim_curve(agg, schedule, spacing).set_index("steps")
            values = curve[f"{metric}_mean"]
            if reference == "ddim1000" and T in curve.index:
                cols[f"{schedule}/{spacing}"] = values / values[T]
            elif reference == "ddpm1000" and not ddpm.empty:
                cols[f"{schedule}/{spacing}"] = values / ddpm.iloc[0]
            else:
                notes.append(f"{schedule}/{spacing}: no {reference} row, skipped")
    table = pd.DataFrame(cols)
    paper = pd.Series(DDIM_PAPER_CIFAR10_FID)
    paper_ref = paper[T] if reference == "ddim1000" else DDPM_PAPER_CIFAR10_FID
    # concat (outer join on steps) keeps paper rows for S we did not run, and vice versa
    table = pd.concat([table, (paper / paper_ref).rename("ddim_paper_cifar10")], axis=1)
    return table.sort_index(ascending=False), notes


def seed_count_notes(agg: pd.DataFrame) -> list[str]:
    """Flag conditions with fewer seeds than the best-covered one, or with 1 seed
    (std is then NaN), since means over different seed sets are compared."""
    usual = int(agg["n_seeds"].max())
    return [
        f"{r.schedule}/{r.sampler}/{r.spacing}/S={int(r.steps)}: "
        f"{int(r.n_seeds)} seed(s)"
        + (f", others up to {usual}" if r.n_seeds != usual else "")
        + ("; std is NaN" if r.n_seeds == 1 else "")
        for r in agg.itertuples()
        if r.n_seeds != usual or r.n_seeds == 1
    ]


def plot_curves(agg: pd.DataFrame, out_dir: Path) -> None:
    metrics = [m for m in METRICS if m != "time_per_image_ms"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for x_col, x_label, name in [("nfe", "NFE (network evaluations per image)", "quality_vs_nfe.png"),
                                 ("time_per_image_ms_median", "median time per image (ms)", "quality_vs_time.png")]:  # fmt: skip
        fig, axes = plt.subplots(1, len(metrics), figsize=(4.5 * len(metrics), 4))
        for ax, metric in zip(axes, metrics, strict=True):
            for color, (schedule, rows) in zip(colors, agg.groupby("schedule")):
                styles = ["-", "--", ":", "-."]
                for i, spacing in enumerate(ddim_spacings(agg)):
                    style = styles[i % len(styles)]
                    ddim = ddim_curve(agg, schedule, spacing)
                    ax.errorbar(
                        ddim[x_col],
                        ddim[f"{metric}_mean"],
                        yerr=ddim[f"{metric}_std"].fillna(0),
                        marker="o",
                        capsize=3,
                        color=color,
                        linestyle=style,
                        label=f"DDIM {spacing} ({schedule})",
                    )
                ddpm = rows[rows["sampler"] == "ddpm"]
                ax.errorbar(
                    ddpm[x_col],
                    ddpm[f"{metric}_mean"],
                    yerr=ddpm[f"{metric}_std"].fillna(0),
                    marker="*",
                    markersize=12,
                    linestyle="none",
                    capsize=3,
                    color=color,
                    label=f"DDPM 1000 ({schedule})",
                )
            ax.set_xscale("log")
            # Log y keeps broken conditions (FID ~100+) from squashing the rest;
            # KID can be <= 0 (unbiased estimate), so it stays linear then.
            if (agg[f"{metric}_mean"] > 0).all():
                ax.set_yscale("log")
            ax.set_xlabel(x_label)
            ax.set_title(metric)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=150)
        plt.close(fig)


def _condition_name(row: pd.Series) -> str:
    clip = "_clip" if row["clip_x0"] else ""
    return f"{row['sampler']}_{row['spacing']}{clip}_S{int(row['steps'])}"


def select_latest_epoch(results: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Per schedule, keep rows of the latest checkpoint epoch (training extended with
    --resume reruns the sweep; older rows stay in results.csv but are not analyzed)."""
    latest = results.groupby("schedule")["ckpt_epoch"].transform("max")
    old = results["ckpt_epoch"] != latest
    notes = [
        f"{schedule}: using checkpoint epoch {int(epoch)}; "
        f"{int((old & (results['schedule'] == schedule)).sum())} row(s) of older "
        "epochs excluded"
        for schedule, epoch in results.groupby("schedule")["ckpt_epoch"].max().items()
        if (old & (results["schedule"] == schedule)).any()
    ]
    return results[~old], notes


def select_clip_variant(
    results: pd.DataFrame, ddpm_clip: bool, ddim_clip: bool
) -> tuple[pd.DataFrame, list[str]]:
    """Keep only the runs with the selected clip_x0 per sampler, so every schedule has
    a single DDPM-1000 baseline and a single DDIM curve per spacing."""
    keep = pd.Series(True, index=results.index)
    notes = []
    for sampler, clip in (("ddpm", ddpm_clip), ("ddim", ddim_clip)):
        other = (results["sampler"] == sampler) & (results["clip_x0"] != clip)
        keep &= ~other
        if other.any():
            notes.append(
                f"{sampler.upper()} runs with clip_x0={clip} are analyzed; "
                f"{int(other.sum())} {sampler.upper()} row(s) with "
                f"clip_x0={not clip} excluded"
            )
    return results[keep], notes


def _load_samples(runs: Path, row: pd.Series, seed: int) -> np.ndarray:
    path = runs / "samples" / row["schedule"] / f"{_condition_name(row)}_seed{seed}.npz"
    return np.load(path)["images"]


def _seeds(results: pd.DataFrame, row: pd.Series) -> set[int]:
    cols = ["schedule", "sampler", "spacing", "clip_x0", "steps"]
    match = (results[cols] == row[cols].values).all(axis=1)
    return set(results.loc[match, "seed"].astype(int))


def plot_sample_rows(
    agg: pd.DataFrame,
    results: pd.DataFrame,
    runs: Path,
    out_dir: Path,
    n_cols: int = 12,
) -> list[str]:
    """One row per condition at the smallest seed shared by all conditions of the
    schedule: same seed -> same x_T, so rows show the same images at different S."""
    notes = []
    for schedule, rows in agg.groupby("schedule"):
        shared = set.intersection(*(_seeds(results, r) for _, r in rows.iterrows()))
        if not shared:
            notes.append(f"samples_{schedule}.png: no seed shared by all conditions")
            continue
        seed = min(shared)
        cols = min(
            n_cols, min(len(_load_samples(runs, r, seed)) for _, r in rows.iterrows())
        )
        rows = rows.sort_values(
            ["sampler", "spacing", "steps"], ascending=[False, True, False]
        )
        fig, axes = plt.subplots(
            len(rows), cols, figsize=(cols * 0.8, len(rows) * 0.9), squeeze=False
        )
        for r, (_, row) in enumerate(rows.iterrows()):
            imgs = _load_samples(runs, row, seed)
            for c in range(cols):
                ax = axes[r, c]
                ax.imshow(imgs[c], cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([])
                ax.set_yticks([])
            axes[r, 0].set_ylabel(
                f"{row['sampler']} {row['spacing']}\nS={int(row['steps'])}",
                fontsize=7,
                rotation=0,
                ha="right",
                va="center",
            )
        fig.suptitle(f"{schedule} schedule, seed {seed}")
        fig.tight_layout()
        fig.savefig(out_dir / f"samples_{schedule}.png", dpi=150)
        plt.close(fig)
    return notes


@torch.no_grad()
def plot_failures(
    agg: pd.DataFrame,
    results: pd.DataFrame,
    runs: Path,
    classifier_path: Path,
    out_dir: Path,
    device: torch.device,
    k: int = 32,
) -> None:
    """Per condition (its smallest seed), the k samples the classifier is least
    confident about."""
    clf = load_classifier(classifier_path, device)
    for _, row in agg.iterrows():
        seed = min(_seeds(results, row))
        imgs = _load_samples(runs, row, seed)
        x = to_model_range(torch.from_numpy(imgs))
        conf = torch.cat(
            [
                clf(x[i : i + 500].to(device)).softmax(1).max(1).values.cpu()
                for i in range(0, len(x), 500)
            ]
        )
        shown = min(k, len(conf))
        idx = conf.argsort()[:shown]
        n_rows = math.ceil(shown / 8)
        fig, axes = plt.subplots(n_rows, 8, figsize=(8 * 0.9, n_rows), squeeze=False)
        for ax in axes.flat[shown:]:
            ax.axis("off")
        for ax, i in zip(axes.flat, idx.tolist(), strict=False):
            ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{conf[i]:.2f}", fontsize=6)
            ax.axis("off")
        name = f"{row['schedule']}_{_condition_name(row)}"
        fig.suptitle(
            f"lowest classifier confidence: {name}, seed {seed} "
            f"(mean conf {conf.mean():.3f})",
            fontsize=8,
        )
        fig.tight_layout()
        fig.savefig(out_dir / f"failures_{name}.png", dpi=150)
        plt.close(fig)


@torch.no_grad()
def sample_diagnostics(
    agg: pd.DataFrame,
    results: pd.DataFrame,
    runs: Path,
    classifier_path: Path,
    device: torch.device,
) -> tuple[pd.DataFrame, list[str]]:
    """Per condition and seed: mean squared pixel distance ([0, 1] scale) to the DDIM
    S = T samples of the same seed (same x_T), total-variation distance of the
    predicted class fractions from uniform, mean classifier confidence, and the
    predicted class fractions. A seed without a DDIM S = T run gets NaN distance."""
    clf = load_classifier(classifier_path, device)
    out, notes = [], []
    for _, row in agg.iterrows():
        ref = agg[
            (agg["schedule"] == row["schedule"])
            & (agg["sampler"] == "ddim")
            & (agg["spacing"] == "ddim")
            & (agg["steps"] == T)
        ]
        ref_seeds = _seeds(results, ref.iloc[0]) if len(ref) else set()
        for seed in sorted(_seeds(results, row)):
            imgs = _load_samples(runs, row, seed)
            x = to_model_range(torch.from_numpy(imgs))
            probs = torch.cat(
                [
                    clf(x[i : i + 500].to(device)).softmax(1).cpu()
                    for i in range(0, len(x), 500)
                ]
            )
            n_classes = probs.shape[1]
            frac = np.bincount(probs.argmax(1).numpy(), minlength=n_classes) / len(x)
            if seed in ref_seeds:
                ref_imgs = _load_samples(runs, ref.iloc[0], seed).astype(np.float64)
                mse = float(((imgs / 255.0 - ref_imgs / 255.0) ** 2).mean())
            else:
                mse = float("nan")
                notes.append(
                    f"diagnostics {row['schedule']}/{_condition_name(row)} seed {seed}: "
                    "no DDIM S=T run with this seed, pairwise MSE is NaN"
                )
            out.append(
                {
                    **{c: row[c] for c in GROUP},
                    "seed": seed,
                    "mse_vs_ddim1000": mse,
                    "class_tv": float(0.5 * np.abs(frac - 1 / n_classes).sum()),
                    "mean_confidence": float(probs.max(1).values.mean()),
                    **{f"class_frac_{c}": float(frac[c]) for c in range(n_classes)},
                }
            )
    return pd.DataFrame(out), notes


def analyze(
    runs: Path,
    classifier_path: Path,
    device: torch.device,
    ratio: float = 1.1,
    ddpm_clip: bool = True,
    ddim_clip: bool = True,
) -> Path:
    out_dir = runs / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    results, notes = select_latest_epoch(pd.read_csv(runs / "results.csv"))
    results, clip_notes = select_clip_variant(results, ddpm_clip, ddim_clip)
    notes += clip_notes
    agg = aggregate(results)
    agg.to_csv(out_dir / "summary.csv", index=False)
    notes += seed_count_notes(agg)

    rq = {
        metric: [
            degradation_point(agg, schedule, spacing, metric, ratio, results)
            for schedule in sorted(agg["schedule"].unique())
            for spacing in ddim_spacings(agg)
        ]
        # KID is excluded: its unbiased mean can be ~0 or negative, so a ratio
        # threshold on it is meaningless. KID stays in summary.csv and the plots.
        for metric in ["fid_inception", "fid_classifier"]
    }
    (out_dir / "rq.json").write_text(json.dumps(rq, indent=2))
    rel = {}
    for reference in ("ddim1000", "ddpm1000"):
        rel[reference], ref_notes = relative_fid(agg, reference)
        rel[reference].to_csv(out_dir / f"relative_fid_vs_{reference}.csv")
        notes += ref_notes

    plot_curves(agg, out_dir)
    notes += plot_sample_rows(agg, results, runs, out_dir)
    plot_failures(agg, results, runs, classifier_path, out_dir, device)
    diag, diag_notes = sample_diagnostics(agg, results, runs, classifier_path, device)
    diag.to_csv(out_dir / "diagnostics.csv", index=False)
    notes += diag_notes

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(agg.to_string(index=False))
        for reference, table in rel.items():
            print(f"\nFID relative to {reference}:\n", table.to_string())
    for r in rq["fid_inception"]:
        print(
            f"RQ1 [{r['schedule']}/{r['spacing']}] min steps with FID <= {ratio}x "
            f"DDPM-1000: {r['min_steps']}, speed-up {r.get('speedup')}, "
            f"seeds passing {r.get('seeds_passing')}"
            + (f" ({r['missing']})" if "missing" in r else "")
        )
    (out_dir / "notes.txt").write_text("\n".join(notes) + "\n")
    for note in notes:
        print(f"NOTE: {note}")
    return out_dir
