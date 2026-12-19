"""Train the aberration estimator on generated shards and report what one correction achieves."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from tem_align import provenance
from tem_align.aberrations import Aberrations, phase_error, ronch_score
from tem_align.config import Config


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 60
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    width: int = 32
    seed: int = 0
    val_shards: int = 2  # the last shards of the folder are held out for validation
    frames: tuple[int, ...] | None = None  # indices of the defocus offsets to use; None = all


def load_shards(folder: Path) -> list[Path]:
    paths = sorted(Path(folder).glob("shard_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no shard_*.npz in {folder}")
    return paths


def read(paths: list[Path], frames: tuple[int, ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Images and labels of the shards; ``frames`` selects defocus offsets by index."""
    images, labels = [], []
    for path in paths:
        with np.load(path) as shard:
            stack = shard["images"]
            images.append(stack if frames is None else stack[:, list(frames)])
            labels.append(shard["labels"])
    return np.concatenate(images), np.concatenate(labels)


def one_step_report(labels: np.ndarray, predictions: np.ndarray, cfg: Config) -> dict:
    """What a single correction with these predictions would leave, by starting quality.

    The residual after applying ``-prediction`` is ``label - prediction``; its score is
    computed with our replica of the simulator's score (scripts/replica_check.py), not by the simulator.
    """
    start = np.array([phase_error(Aberrations.from_array(v), cfg.wavelength_pm, cfg.score_cone_mrad) for v in labels])
    after = np.array([phase_error(Aberrations.from_array(v), cfg.wavelength_pm, cfg.score_cone_mrad) for v in labels - predictions])
    score = np.array([ronch_score(e) for e in after])
    bins = [(0, 1), (1, 4), (4, 20), (20, 100), (100, np.inf)]
    report = {"abs_error_median": np.median(np.abs(labels - predictions), axis=0).round(3).tolist(), "bins": []}
    for low, high in bins:
        pick = (start >= low) & (start < high)
        if pick.any():
            report["bins"].append({
                "start_phase_error": [low, None if np.isinf(high) else high], "n": int(pick.sum()),
                "after_median": round(float(np.median(after[pick])), 2),
                "after_p90": round(float(np.percentile(after[pick], 90)), 2),
                "improved_fraction": round(float((after[pick] < start[pick]).mean()), 3),
                "score_mean_after": round(float(score[pick].mean()), 1),
            })
    return report


def train(cfg: Config, tc: TrainConfig, data: Path, out: Path, device: str = "cuda") -> dict:
    import torch
    from torch import nn

    from tem_align.model import RonchNet, encode

    torch.manual_seed(tc.seed)
    np.random.default_rng(tc.seed)
    paths = load_shards(data)
    if len(paths) <= tc.val_shards:
        raise ValueError("need more shards than val_shards")
    x_train, y_train = read(paths[: -tc.val_shards], tc.frames)
    x_val, y_val = read(paths[-tc.val_shards :], tc.frames)
    # float16 on the GPU: 0.66 MB per sample, so tens of thousands of samples fit on one A100
    xt, yt = torch.from_numpy(x_train).to(device), torch.from_numpy(y_train).to(device)
    xv, yv = torch.from_numpy(x_val).to(device), torch.from_numpy(y_val).to(device)
    with np.load(paths[0]) as first:
        input_bin = int(first["bin_factor"]) if "bin_factor" in first.files else 1
        all_offsets = [float(v) for v in first["offsets_nm"]] if "offsets_nm" in first.files else []
    offsets = all_offsets if tc.frames is None else [all_offsets[i] for i in tc.frames]
    model = RonchNet(frames=xt.shape[1], width=tc.width, size=xt.shape[-1], input_bin=input_bin).to(device)
    steps = tc.epochs * (len(xt) // tc.batch_size)
    optim = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=tc.lr, total_steps=steps, pct_start=0.05)
    loss_fn = nn.SmoothL1Loss(beta=0.1)
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))
    generator = torch.Generator(device=device).manual_seed(tc.seed)
    out.mkdir(parents=True, exist_ok=True)
    history, start = [], time.time()

    def predict_val() -> tuple[float, np.ndarray]:
        model.eval()
        preds, losses = [], []
        with torch.no_grad(), torch.autocast(device_type=device.split(":")[0], enabled=device.startswith("cuda")):
            for i in range(0, len(xv), 512):
                enc = model(xv[i : i + 512])
                losses.append(loss_fn(enc.float(), encode(yv[i : i + 512])).item() * len(enc))
                preds.append(enc.float())
        from tem_align.model import decode

        return sum(losses) / len(xv), decode(torch.cat(preds)).cpu().numpy()

    for epoch in range(tc.epochs):
        model.train()
        order = torch.randperm(len(xt), device=device, generator=generator)
        total = 0.0
        for i in range(0, len(order) - tc.batch_size + 1, tc.batch_size):
            idx = order[i : i + tc.batch_size]
            with torch.autocast(device_type=device.split(":")[0], enabled=device.startswith("cuda")):
                loss = loss_fn(model(xt[idx]).float(), encode(yt[idx]))
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            total += loss.item()
        val_loss, _ = predict_val()
        history.append({"epoch": epoch + 1, "train_loss": total / (len(order) // tc.batch_size), "val_loss": val_loss, "seconds": round(time.time() - start)})
        print(json.dumps(history[-1]), flush=True)

    val_loss, predictions = predict_val()
    report = one_step_report(y_val, predictions, cfg)
    torch.save({"state_dict": model.state_dict(), "frames": xt.shape[1], "width": tc.width, "size": xt.shape[-1], "input_bin": input_bin, "offsets_nm": offsets}, out / "model.pt")
    result = {
        "train_samples": len(xt), "val_samples": len(xv), "val_loss": val_loss, "one_step": report, "history": history,
        "input_bin": input_bin, "frame_side": int(xt.shape[-1]), "offsets_nm": offsets,
        "train_config": asdict(tc), "data": str(data), "val_shards": [p.name for p in paths[-tc.val_shards :]],
        "provenance": provenance.collect(cfg.as_dict(), seed=tc.seed),
    }
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result
