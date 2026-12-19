"""Train the set regressor on a list of volumes.

Run:  CUDA_VISIBLE_DEVICES=1 python -m semafas.train --split kit --fold 0 --out runs/kit0

Choose the GPU with CUDA_VISIBLE_DEVICES, not with --device: with several GPUs visible PyTorch
also opens a context on the first GPU.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F  # noqa: N812

from semafas import provenance, volumes
from semafas.model import MAX_OFFSET, SetRegressor, offsets_from_logits

MAX_SET = 5


class Sampler:
    """Draws training sets: a current position, and up to four other positions of the same volume."""

    def __init__(self, data: dict[str, tuple[np.ndarray, np.ndarray]], crop: int, seed: int):
        self.data, self.crop = data, crop
        self.names = sorted(data)
        self.rng = np.random.default_rng(seed)
        self.index = {v: {tuple(c): i for i, c in enumerate(data[v][1].tolist())} for v in self.names}

    def batch(self, size: int, augment: bool = True):
        rng, c = self.rng, self.crop
        images = np.zeros((size, MAX_SET, c, c), dtype=np.float32)
        rel = np.zeros((size, MAX_SET, 3), dtype=np.float32)
        mask = np.zeros((size, MAX_SET), dtype=bool)
        target = np.zeros((size, 3), dtype=np.int64)
        for b in range(size):
            name = self.names[rng.integers(len(self.names))]
            imgs, coords = self.data[name]
            lookup = self.index[name]
            half = int(coords.max())
            cur = coords[rng.integers(len(coords))].astype(int)
            k = int(rng.choice([1, 2, 3, 4, 5], p=[0.15, 0.3, 0.25, 0.2, 0.1]))
            picks = [cur]
            while len(picks) < k:
                if rng.uniform() < 0.5:   # a neighbour, as after a probe step
                    other = cur + rng.integers(-2, 3, size=3) * (rng.uniform(size=3) < 0.6)
                else:                     # anywhere, as after a long jump
                    other = rng.integers(-half, half + 1, size=3)
                other = np.clip(other, -half, half)
                if not any((other == p).all() for p in picks):
                    picks.append(other)
                elif rng.uniform() < 0.2:
                    break
            h, w = imgs.shape[1:]
            top, left = rng.integers(h - c + 1), rng.integers(w - c + 1)
            gain, bias = (rng.uniform(0.8, 1.25), rng.uniform(-0.08, 0.08)) if augment else (1.0, 0.0)
            for j, p in enumerate(picks):
                frame = imgs[lookup[tuple(int(v) for v in p)], top: top + c, left: left + c].astype(np.float32) / 255.0
                if augment:
                    frame = frame * gain + bias + rng.normal(0, 0.02, frame.shape).astype(np.float32)
                images[b, j], rel[b, j], mask[b, j] = frame, p - cur, True
            target[b] = cur + MAX_OFFSET
        return (torch.from_numpy(images)[:, :, None], torch.from_numpy(rel), torch.from_numpy(mask), torch.from_numpy(target))


def evaluate(model, sampler: Sampler, device: str, batches: int = 40, size: int = 64) -> dict:
    """Exact-hit rate (all three axes right) on freshly drawn sets, by number of images in the set."""
    model.eval()
    hits: dict[int, list[float]] = {}
    with torch.no_grad():
        for _ in range(batches):
            images, rel, mask, target = (t.to(device) for t in sampler.batch(size, augment=False))
            pred, _ = offsets_from_logits(model(images, rel, mask))
            exact = (pred + MAX_OFFSET == target).all(dim=1).float().cpu().numpy()
            for k, e in zip(mask.sum(dim=1).cpu().numpy(), exact, strict=True):
                hits.setdefault(int(k), []).append(float(e))
    model.train()
    return {f"exact_k{k}": round(float(np.mean(v)), 4) for k, v in sorted(hits.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("external/SEM-FASTGym/data/sem_fastgym_v1"))
    parser.add_argument("--kit", type=Path, default=Path("external/SEM-FASTGym"))
    parser.add_argument("--split", choices=["kit", "session"], default="kit")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--crop", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    folds = volumes.kit_folds(args.kit / "configs/folds_cv5.json") if args.split == "kit" else volumes.session_folds(args.data / "volumes.csv")
    fold = folds[args.fold]
    train_ids, val_ids = volumes.inner_split(fold["train"], seed=args.seed)
    cache = Path("data/derived/volumes")
    train = Sampler({v: volumes.load_volume(args.data, v, cache) for v in train_ids}, args.crop, args.seed)
    val = Sampler({v: volumes.load_volume(args.data, v, cache) for v in val_ids}, args.crop, args.seed + 1)

    model = SetRegressor().to(args.device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=args.lr, total_steps=args.iterations, pct_start=0.05)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "fold": fold, "train": train_ids, "inner_val": val_ids,
            "provenance": provenance.collect({}, upstream={"kit": args.kit}), "torch": torch.__version__}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    log, started, running = [], time.time(), []
    for it in range(1, args.iterations + 1):
        images, rel, mask, target = (t.to(args.device, non_blocking=True) for t in train.batch(args.batch))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
            logits = model(images, rel, mask)
        loss = F.cross_entropy(logits.float().flatten(0, 1), target.flatten())
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sched.step()
        running.append(loss.item())
        if it % 1000 == 0 or it == args.iterations:
            row = {"iteration": it, "train_loss": round(float(np.mean(running)), 4), "seconds": round(time.time() - started),
                   **evaluate(model, val, args.device)}
            running = []
            log.append(row)
            print(json.dumps(row), flush=True)
            (args.out / "log.json").write_text(json.dumps(log, indent=1))
            torch.save(model.state_dict(), args.out / "model.pt")  # last iteration; no selection on any held-out data


if __name__ == "__main__":
    main()
