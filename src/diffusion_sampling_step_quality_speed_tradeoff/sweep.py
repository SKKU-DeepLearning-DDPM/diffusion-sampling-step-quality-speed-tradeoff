"""Sampling sweep over (schedule, sampler, spacing, steps, seed): time the sampler, save samples,
score FID/KID on Inception and classifier features, append one row per run to results.csv.

Rows already present in results.csv are skipped, so an interrupted sweep can be rerun.
The checkpoint epoch is part of a row's identity: after training a schedule further,
the same sweep runs again for the new epoch (its sample files overwrite the old ones)
and analysis uses the latest epoch per schedule. Rows recorded with a different n,
device or classifier are an error, not a skip, since they would be averaged together."""

import csv
import hashlib
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .classifier import load_classifier
from .data import test_images, to_model_range, to_uint8
from .device import synchronize
from .features import ClassifierFeatures, InceptionFeatures, extract
from .metrics import fid, kid
from .samplers import ddim_timesteps, draw_x_T, nfe, sample
from .schedule import NoiseSchedule

RESULT_FIELDS = [
    "schedule", "sampler", "spacing", "clip_x0", "steps", "nfe", "seed", "n", "ckpt_epoch", "device", "classifier_sha256",
    "total_time_s", "time_per_image_ms",
    "fid_inception", "kid_inception_mean", "kid_inception_std",
    "fid_classifier", "kid_classifier_mean", "kid_classifier_std",
]  # fmt: skip


Key = tuple[str, str, str, bool, int, int]


@dataclass(frozen=True)
class Condition:
    """One sampling run. `spacing` is the DDIM timestep sub-sequence; it is "full" for
    DDPM, and "ddim" for DDIM with steps == T, where every spacing gives range(T).
    `clip_x0` is whether the sampler clips its x0 prediction to [-1, 1]."""

    schedule: str
    sampler: str
    spacing: str
    clip_x0: bool
    steps: int
    seed: int

    @property
    def key(self) -> Key:
        return (
            self.schedule,
            self.sampler,
            self.spacing,
            self.clip_x0,
            self.steps,
            self.seed,
        )

    @property
    def name(self) -> str:
        clip = "_clip" if self.clip_x0 else ""
        return f"{self.sampler}_{self.spacing}{clip}_S{self.steps}"

    def sample_path(self, runs: Path) -> Path:
        return runs / "samples" / self.schedule / f"{self.name}_seed{self.seed}.npz"


def conditions(
    schedule: str,
    ddim_steps: list[int],
    seeds: list[int],
    T: int,
    spacing: str = "ddim",
    include_ddpm: bool = True,
    ddpm_clip: bool = True,
    ddim_clip: bool = True,
) -> list[Condition]:
    out = (
        [
            Condition(schedule, "ddpm", "full", ddpm_clip, T, s)
            for s in dict.fromkeys(seeds)
        ]
        if include_ddpm
        else []
    )
    out += [
        Condition(schedule, "ddim", "ddim" if S == T else spacing, ddim_clip, S, s)
        for S in dict.fromkeys(ddim_steps)  # drop duplicate step counts, keep order
        for s in dict.fromkeys(seeds)
    ]
    return out


def generate(
    model: nn.Module,
    schedule: NoiseSchedule,
    cond: Condition,
    n: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Return (uint8 images (n, 28, 28), wall-clock seconds for sampling only).

    The same seed gives the same x_T for every sampler and step count. Drawing x_T,
    the host/device copies and the uint8 conversion happen outside the timed region."""
    x_T = draw_x_T(n, cond.seed).to(device)
    noise_gen = torch.Generator(device=device).manual_seed(cond.seed)
    synchronize(device)
    t0 = time.perf_counter()
    chunks = [
        sample(
            model,
            schedule,
            cond.sampler,
            cond.steps,
            x_T[i : i + batch_size],
            noise_gen,
            spacing=cond.spacing,
            clip_x0=cond.clip_x0,
        )
        for i in range(0, n, batch_size)
    ]
    synchronize(device)
    seconds = time.perf_counter() - t0
    return to_uint8(torch.cat(chunks)).cpu(), seconds


def warm_up(
    model: nn.Module, schedule: NoiseSchedule, batch_size: int, device: torch.device
) -> None:
    """One short untimed sampling run at the timed batch size, so kernel compilation
    and allocator growth are not charged to the first timed condition."""
    x_T = draw_x_T(batch_size, 0).to(device)
    sample(model, schedule, "ddim", 10, x_T, torch.Generator(device=device))
    synchronize(device)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_reference_features(
    data_root: Path, classifier_path: Path, out_path: Path, device: torch.device
) -> None:
    """Cache test-set features (the FID/KID reference) for both extractors."""
    images, _ = test_images(data_root)
    inception = extract(InceptionFeatures(), images, device)
    clf = extract(
        ClassifierFeatures(load_classifier(classifier_path, device)), images, device
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        inception=inception.astype(np.float32),
        classifier=clf.astype(np.float32),
        classifier_sha256=file_sha256(classifier_path),
    )
    print(f"saved reference features {inception.shape} / {clf.shape} -> {out_path}")


def done_keys(
    results_csv: Path, n: int, device: str, classifier_sha256: str
) -> set[tuple[Key, int]]:
    """(condition key, checkpoint epoch) of finished runs. Raises if a finished run
    used another n, device or classifier than this sweep."""
    if not results_csv.exists():
        return set()
    done = set()
    wanted = {"n": str(n), "device": device, "classifier_sha256": classifier_sha256}
    with results_csv.open() as f:
        for r in csv.DictReader(f):
            key = (
                r["schedule"],
                r["sampler"],
                r["spacing"],
                r["clip_x0"] == "True",
                int(r["steps"]),
                int(r["seed"]),
            )
            diff = {k: (r[k], v) for k, v in wanted.items() if r[k] != v}
            if diff:
                raise ValueError(
                    f"{results_csv} has {key} with different settings "
                    f"(recorded, now): {diff}. Their metrics or timings would be "
                    "averaged together; move results.csv aside or use another --runs."
                )
            done.add((key, int(r["ckpt_epoch"])))
    return done


def append_result(results_csv: Path, row: dict) -> None:
    new = not results_csv.exists()
    with results_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def run_sweep(
    model: nn.Module,
    schedule: NoiseSchedule,
    conds: list[Condition],
    runs: Path,
    classifier_path: Path,
    ref_path: Path,
    device: torch.device,
    ckpt_epoch: int,
    n: int = 5000,
    batch_size: int = 500,
) -> None:
    for cond in conds:  # fail before hours of sampling, not in the middle
        if cond.schedule != schedule.name:
            raise ValueError(
                f"condition {cond} does not match model schedule {schedule.name!r}"
            )
        if cond.sampler == "ddim":
            ddim_timesteps(schedule.T, cond.steps, cond.spacing)
    results_csv = runs / "results.csv"
    clf_sha = file_sha256(classifier_path)
    done = done_keys(results_csv, n, device.type, clf_sha)
    todo = [c for c in conds if (c.key, ckpt_epoch) not in done]
    print(f"{len(conds) - len(todo)} done, {len(todo)} to run")
    if not todo:
        return

    ref = np.load(ref_path)
    saved_sha = str(ref["classifier_sha256"]) if "classifier_sha256" in ref else None
    if saved_sha != clf_sha:
        raise ValueError(
            f"{ref_path} was not computed with the current {classifier_path}; "
            "rerun ref-stats so reference and sample features use the same classifier"
        )
    ref_inc, ref_clf = (
        ref["inception"].astype(np.float64),
        ref["classifier"].astype(np.float64),
    )
    inception = InceptionFeatures()
    clf_feat = ClassifierFeatures(load_classifier(classifier_path, device))

    warm_up(model, schedule, min(batch_size, n), device)
    for cond in todo:
        images, seconds = generate(model, schedule, cond, n, batch_size, device)
        path = cond.sample_path(runs)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, images=images.numpy())

        x = to_model_range(images)
        inc = extract(inception, x, device)
        clf = extract(clf_feat, x, device)
        kid_i, kid_i_std = kid(inc, ref_inc)
        kid_c, kid_c_std = kid(clf, ref_clf)
        row = {
            **asdict(cond),
            "nfe": nfe(cond.sampler, cond.steps, schedule.T),
            "n": n,
            "ckpt_epoch": ckpt_epoch,
            "device": device.type,
            "classifier_sha256": clf_sha,
            "total_time_s": seconds,
            "time_per_image_ms": seconds / n * 1000,
            "fid_inception": fid(inc, ref_inc),
            "kid_inception_mean": kid_i,
            "kid_inception_std": kid_i_std,
            "fid_classifier": fid(clf, ref_clf),
            "kid_classifier_mean": kid_c,
            "kid_classifier_std": kid_c_std,
        }
        append_result(results_csv, row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
