import pytest
import torch
from torch.utils.data import TensorDataset

from diffusion_sampling_step_quality_speed_tradeoff.train import (
    TrainConfig,
    load_ema_model,
    train,
)


def _ds(n: int) -> TensorDataset:
    return TensorDataset(
        torch.rand(n, 1, 28, 28) * 2 - 1, torch.zeros(n, dtype=torch.long)
    )


def test_train_resume_extends_epochs_and_rejects_changed_config(tmp_path):
    cpu = torch.device("cpu")
    cfg = TrainConfig(schedule="cosine", epochs=1, batch_size=4)
    train(cfg, _ds(8), _ds(4), tmp_path, cpu, max_steps_per_epoch=1)
    with pytest.raises(FileExistsError):
        train(cfg, _ds(8), _ds(4), tmp_path, cpu)

    train(TrainConfig(schedule="cosine", epochs=2, batch_size=4), _ds(8), _ds(4),
          tmp_path, cpu, resume=True, max_steps_per_epoch=1)  # fmt: skip
    _, schedule, epoch = load_ema_model(tmp_path / "ckpt.pt", cpu)
    assert (schedule.name, epoch) == ("cosine", 2)

    changed = TrainConfig(schedule="cosine", epochs=3, batch_size=4, lr=1e-3)
    with pytest.raises(ValueError, match="lr"):
        train(changed, _ds(8), _ds(4), tmp_path, cpu, resume=True)
