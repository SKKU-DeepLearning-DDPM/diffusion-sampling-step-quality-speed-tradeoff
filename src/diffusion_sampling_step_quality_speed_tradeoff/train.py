"""DDPM training with EMA, per-epoch validation loss, checkpointing and resume."""

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .device import synchronize
from .diffusion import ddpm_loss
from .model import UNet, count_parameters
from .schedule import NoiseSchedule, make_schedule


@dataclass
class TrainConfig:
    schedule: str = "linear"
    T: int = 1000
    epochs: int = 30
    batch_size: int = 128
    lr: float = 2e-4
    ema_decay: float = 0.999
    seed: int = 0
    grad_clip: float = 1.0


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    for e, p in zip(ema.parameters(), model.parameters(), strict=True):
        e.lerp_(p, 1 - decay)


@torch.no_grad()
def validation_loss(
    model: nn.Module, schedule: NoiseSchedule, loader: DataLoader, device: torch.device
) -> float:
    """Mean loss over the val set with fixed (t, eps) draws so epochs are comparable."""
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    total, count = 0.0, 0
    for x0, _ in loader:
        x0 = x0.to(device)
        total += ddpm_loss(model, schedule, x0, gen).item() * len(x0)
        count += len(x0)
    return total / count


def save_checkpoint(
    path: Path,
    model: nn.Module,
    ema: nn.Module,
    opt: torch.optim.Optimizer,
    cfg: TrainConfig,
    epoch: int,
    gen: torch.Generator,
) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "opt": opt.state_dict(),
            "config": asdict(cfg),
            "epoch": epoch,
            "rng": gen.get_state(),
        },
        tmp,
    )
    tmp.replace(path)


def load_ema_model(path: Path, device: torch.device) -> tuple[UNet, NoiseSchedule, int]:
    """Load the EMA weights for sampling, the schedule they were trained on, and the
    number of epochs trained."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = UNet()
    model.load_state_dict(ckpt["ema"])
    model.to(device).eval()
    cfg = ckpt["config"]
    return model, make_schedule(cfg["schedule"], cfg["T"]), ckpt["epoch"]


def train(
    cfg: TrainConfig,
    train_ds: Dataset,
    val_ds: Dataset,
    out_dir: Path,
    device: torch.device,
    resume: bool = False,
    max_steps_per_epoch: int | None = None,
) -> Path:
    """Train until cfg.epochs. With resume=True, continue from out_dir/ckpt.pt (cfg.epochs may be raised)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "log.jsonl"
    schedule = make_schedule(cfg.schedule, cfg.T)

    torch.manual_seed(cfg.seed)
    model = UNet().to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gen = torch.Generator().manual_seed(cfg.seed)
    start_epoch = 0

    if resume:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        # Only `epochs` may change on resume; anything else would silently train a
        # different model than the checkpoint started.
        saved = {k: v for k, v in ckpt["config"].items() if k != "epochs"}
        wanted = {k: v for k, v in asdict(cfg).items() if k != "epochs"}
        if saved != wanted:
            diff = {k: (saved.get(k), wanted.get(k)) for k in saved | wanted
                    if saved.get(k) != wanted.get(k)}  # fmt: skip
            raise ValueError(
                f"resume config differs from the checkpoint (checkpoint, now): {diff}"
            )
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        gen.set_state(ckpt["rng"])
        start_epoch = ckpt["epoch"]
    elif ckpt_path.exists():
        raise FileExistsError(
            f"{ckpt_path} exists; pass resume=True (--resume) or use a new out_dir"
        )

    print(
        f"UNet params: {count_parameters(model):,} | schedule={cfg.schedule} | device={device}"
    )
    loader_gen = torch.Generator().manual_seed(cfg.seed + start_epoch)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        generator=loader_gen,
    )
    val_loader = DataLoader(val_ds, batch_size=512)

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        synchronize(device)
        t0 = time.perf_counter()
        running, steps = 0.0, 0
        for x0, _ in train_loader:
            loss = ddpm_loss(model, schedule, x0.to(device), gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            update_ema(ema, model, cfg.ema_decay)
            running += loss.item()
            steps += 1
            if max_steps_per_epoch is not None and steps >= max_steps_per_epoch:
                break
        synchronize(device)
        epoch_time = time.perf_counter() - t0
        val = validation_loss(ema, schedule, val_loader, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": running / steps,
            "val_loss_ema": val,
            "epoch_time_s": epoch_time,
        }
        print(json.dumps(record))
        with log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        save_checkpoint(ckpt_path, model, ema, opt, cfg, epoch + 1, gen)
    return ckpt_path
