import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import tyro
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler

from cascade_sol.config import Config, TrainingConfig
from cascade_sol.data.simulate import load_or_simulate
from cascade_sol.models.cascade_model import CascadeModel
from cascade_sol.posterior import DEVICE, build_model, cascade_probabilities
from cascade_sol.scoring import evaluate


def train(config: Config) -> None:
    run_folder = _create_run_folder(config)
    training_records = load_or_simulate(config.train_maps)
    validation_records = load_or_simulate(config.validation_maps)
    seen_records = training_records[: len(validation_records)]

    settings = config.training
    torch.manual_seed(settings.seed)
    model = build_model(config)
    optimizer, schedule = _build_optimizer(model, settings)
    compute_loss = torch.compile(model.loss)

    start_time = time.time()
    recent_losses = []
    for step, (maps, cascades) in enumerate(_load_batches(training_records, settings), start=1):
        loss = compute_loss(maps.to(DEVICE), cascades.to(DEVICE))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.max_gradient_norm)
        optimizer.step()
        schedule.step()
        recent_losses.append(loss.detach())

        if step % (settings.steps // settings.validations) == 0:
            report = {
                "step": step,
                "minutes": (time.time() - start_time) / 60,
                "loss": torch.stack(recent_losses).mean().item(),
                "train_nll": _evaluate_model(model, seen_records)["nll"],
                **_evaluate_model(model, validation_records),
            }
            _save_report(report, run_folder)
            recent_losses.clear()

    torch.save(model.state_dict(), run_folder / "model.pt")


def _create_run_folder(config: Config) -> Path:
    run_folder = Path("runs", config.name)
    run_folder.mkdir(parents=True)
    (run_folder / "config.json").write_text(config.model_dump_json(indent=2))
    source_folder = Path(__file__).parent
    ignore_bytecode = shutil.ignore_patterns("*.pyc")
    shutil.copytree(source_folder, run_folder / "source", ignore=ignore_bytecode)
    return run_folder


class _RecordBatches(Dataset):
    def __init__(self, records: np.ndarray):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, indices: list[int]) -> tuple[Tensor, Tensor]:
        batch = self.records[np.sort(indices)]
        return torch.from_numpy(batch["map"]), torch.from_numpy(batch["cascade"])


def _load_batches(records: np.ndarray, settings: TrainingConfig) -> DataLoader:
    dataset = _RecordBatches(records)
    random_indices = RandomSampler(
        dataset,
        num_samples=settings.steps * settings.batch_size,
        generator=torch.Generator().manual_seed(settings.seed),
    )
    batches_of_indices = BatchSampler(random_indices, settings.batch_size, drop_last=True)
    return DataLoader(dataset, batch_size=None, sampler=batches_of_indices, num_workers=4)


def _build_optimizer(model: CascadeModel, settings: TrainingConfig) -> tuple[AdamW, OneCycleLR]:
    matrices = [parameter for parameter in model.parameters() if parameter.ndim >= 2]
    vectors = [parameter for parameter in model.parameters() if parameter.ndim < 2]
    parameter_groups = [
        {"params": matrices, "weight_decay": settings.weight_decay},
        {"params": vectors, "weight_decay": 0.0},
    ]
    optimizer = AdamW(parameter_groups, lr=settings.learning_rate, fused=True)
    schedule = OneCycleLR(
        optimizer,
        max_lr=settings.learning_rate,
        total_steps=settings.steps,
        pct_start=settings.warmup_fraction,
    )
    return optimizer, schedule


def _evaluate_model(model: CascadeModel, records: np.ndarray) -> dict[str, float]:
    probabilities = cascade_probabilities(model, records["map"])
    return evaluate(probabilities, records["cascade"], records["level"])


def _save_report(report: dict[str, float], run_folder: Path) -> None:
    with (run_folder / "metrics.jsonl").open("a") as file:
        print(json.dumps(report), file=file)
    print("  ".join(f"{name} {value:.4g}" for name, value in report.items()), flush=True)


if __name__ == "__main__":
    train(tyro.cli(Config))
