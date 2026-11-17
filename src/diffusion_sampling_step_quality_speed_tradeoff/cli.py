"""Command line entry point. Run `uv run diffusion-sampling-step-quality-speed-tradeoff -h`."""

import argparse
import json
from pathlib import Path

from .analysis import analyze
from .classifier import train_classifier
from .data import data_statistics, train_val_datasets
from .device import get_device
from .samplers import SPACINGS
from .schedule import SCHEDULES
from .sweep import compute_reference_features, conditions, run_sweep
from .train import TrainConfig, load_ema_model, train

DDIM_STEPS = [1000, 250, 100, 50, 20, 10]


def selected_samplers(ddpm: bool, ddim: bool) -> tuple[bool, bool]:
    """(run DDPM, run DDIM): the flags given, or both when neither is given."""
    if not ddpm and not ddim:
        return True, True
    return ddpm, ddim


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DDPM vs DDIM sampling-step quality/speed trade-off on Fashion-MNIST"
    )
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument(
        "--device", default=None, help="mps | cuda | cpu (default: best available)"
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "data-stats",
        help="split sizes, pixel mean/std, class counts -> runs/data_stats.json",
    )

    t = sub.add_parser("train", help="train a DDPM -> runs/<schedule>/ckpt.pt")
    t.add_argument("--schedule", choices=SCHEDULES, required=True)
    t.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    t.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    t.add_argument("--lr", type=float, default=TrainConfig.lr)
    t.add_argument("--seed", type=int, default=TrainConfig.seed)
    t.add_argument(
        "--resume",
        action="store_true",
        help="continue from the checkpoint up to --epochs",
    )
    t.add_argument(
        "--max-steps-per-epoch", type=int, default=None, help="for smoke tests only"
    )

    c = sub.add_parser(
        "train-classifier",
        help="Fashion-MNIST classifier for feature FID -> runs/classifier.pt",
    )
    c.add_argument("--epochs", type=int, default=10)

    sub.add_parser(
        "ref-stats",
        help="test-set Inception/classifier features -> runs/ref_features.npz",
    )

    s = sub.add_parser(
        "sweep", help="sample + time + FID/KID per condition -> runs/results.csv"
    )
    s.add_argument("--schedule", choices=SCHEDULES, required=True)
    s.add_argument(
        "--steps", type=int, nargs="+", default=DDIM_STEPS, help="DDIM step counts"
    )
    s.add_argument(
        "--spacing",
        choices=SPACINGS,
        default="ddim",
        help="DDIM timestep sub-sequence: ddim = official uniform stride (S=10 starts "
        "at t=900); iddpm = Improved DDPM respacing, evenly from 0 to T-1; quad = "
        "official quadratic, used by DDIM for CIFAR-10 (starts at t=800); trailing = "
        "ddim stride shifted to start at t=T-1 (Lin et al. 2024)",
    )
    s.add_argument(
        "--ddpm-clip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="clip DDPM's x0 prediction to [-1, 1] as Ho et al.'s official sampler "
        "does (default); --no-ddpm-clip = Algorithm 2 of the paper",
    )
    s.add_argument(
        "--ddim-clip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="clip DDIM's x0 prediction to [-1, 1] as Improved DDPM's official "
        "ddim_sample does (default); --no-ddim-clip = official DDIM code",
    )
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument(
        "--ddpm",
        action="store_true",
        help="run the 1000-step DDPM baseline (with neither --ddpm nor --ddim: both)",
    )
    s.add_argument(
        "--ddim",
        action="store_true",
        help="run DDIM at --steps (with neither --ddpm nor --ddim: both)",
    )
    s.add_argument("--n", type=int, default=5000, help="samples per condition")
    s.add_argument("--batch-size", type=int, default=500)

    a = sub.add_parser(
        "analyze", help="summary tables, RQ1/RQ2, figures -> runs/analysis/"
    )
    a.add_argument("--ratio", type=float, default=1.1)
    a.add_argument(
        "--ddpm-clip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="which DDPM-1000 run is the baseline: clipped (default) or "
        "--no-ddpm-clip (Algorithm 2)",
    )
    a.add_argument(
        "--ddim-clip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="which DDIM runs to analyze: clipped (default) or --no-ddim-clip",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = get_device(args.device)
    runs: Path = args.runs
    classifier_path = runs / "classifier.pt"
    ref_path = runs / "ref_features.npz"

    if args.command == "data-stats":
        stats = data_statistics(args.data_root)
        runs.mkdir(parents=True, exist_ok=True)
        (runs / "data_stats.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))

    elif args.command == "train":
        cfg = TrainConfig(
            schedule=args.schedule,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        train_ds, val_ds = train_val_datasets(args.data_root)
        train(
            cfg,
            train_ds,
            val_ds,
            runs / args.schedule,
            device,
            resume=args.resume,
            max_steps_per_epoch=args.max_steps_per_epoch,
        )

    elif args.command == "train-classifier":
        train_ds, val_ds = train_val_datasets(args.data_root)
        acc = train_classifier(
            train_ds, val_ds, classifier_path, device, epochs=args.epochs
        )
        print(f"best val accuracy {acc:.4f} -> {classifier_path}")

    elif args.command == "ref-stats":
        compute_reference_features(args.data_root, classifier_path, ref_path, device)

    elif args.command == "sweep":
        run_ddpm, run_ddim = selected_samplers(args.ddpm, args.ddim)
        model, schedule, ckpt_epoch = load_ema_model(
            runs / args.schedule / "ckpt.pt", device
        )
        steps = args.steps if run_ddim else []
        conds = conditions(
            args.schedule,
            steps,
            args.seeds,
            schedule.T,
            spacing=args.spacing,
            include_ddpm=run_ddpm,
            ddpm_clip=args.ddpm_clip,
            ddim_clip=args.ddim_clip,
        )
        run_sweep(
            model,
            schedule,
            conds,
            runs,
            classifier_path,
            ref_path,
            device,
            ckpt_epoch=ckpt_epoch,
            n=args.n,
            batch_size=args.batch_size,
        )

    elif args.command == "analyze":
        out = analyze(
            runs,
            classifier_path,
            device,
            ratio=args.ratio,
            ddpm_clip=args.ddpm_clip,
            ddim_clip=args.ddim_clip,
        )
        print(f"analysis written to {out}")
