"""Train the next-line network of copilot/control/speed_net.py on the scans of s1_data.py.

    conda run -n microhack python scratches/s1_train.py --data F:/MicroHack_speednet/data --out F:/MicroHack_speednet/w1

Target: true contact line k minus the rule's surface estimate of line k - 1, in units of SCALE_NM. Loss: per-line
centred residual (the allocation ignores offsets) plus `--slope` times the error of its pixel-to-pixel slope.
Validation: the last `--val-seeds` training seeds of every class (never the test seeds). Printed against "no change"
(= the rule's prediction without the shift step), the score the network has to beat.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.control.speed_net import N_CH, N_LINES, SCALE_NM, TRAIN_SEED0, make_net  # noqa: E402


def load(folder: Path, val_seeds: int):
    """Memory-mapped arrays (built once next to the data folder, file by file), so RAM holds only the batches."""
    files = sorted(f for f in folder.glob("*.npz") if not f.name.endswith(".tmp.npz"))
    cache = folder.parent / f"{folder.name}_{len(files)}"
    if not (cache / "seed.npy").exists():
        from numpy.lib.format import open_memmap
        cache.mkdir(exist_ok=True)
        z = np.load(files[0])
        rec = open_memmap(cache / "rec.npy", "w+", np.float16, (len(files),) + z["rec"].shape)
        ideal = open_memmap(cache / "ideal.npy", "w+", np.float32, (len(files),) + z["ideal"].shape)
        seed = np.empty(len(files), np.int64)
        for i, f in enumerate(files):
            z = np.load(f)
            rec[i], ideal[i], seed[i] = z["rec"], z["ideal"], int(z["seed"])
        rec.flush(), ideal.flush()
        del rec, ideal
        np.save(cache / "seed.npy", seed)                 # written last: marks the cache complete
    seed = np.load(cache / "seed.npy")
    val = (seed - TRAIN_SEED0) % 1000 >= 48 - val_seeds
    return np.load(cache / "rec.npy", mmap_mode="r"), np.load(cache / "ideal.npy", mmap_mode="r"), val


def batch(rec, ideal, scans, rng, size):
    i = rng.choice(scans, size)
    k = rng.integers(N_LINES, rec.shape[1], size)
    x = np.stack([rec[a, b - N_LINES:b] for a, b in zip(i, k)]).astype(np.float32)   # (B, L, C, n)
    base = x[:, -1, 0].copy()
    m = base.mean(axis=1)[:, None]
    x[:, :, :5] = (x[:, :, :5] - m[:, None, None]) / SCALE_NM
    y = (ideal[i, k] - base) / SCALE_NM
    return torch.from_numpy(x.reshape(size, N_LINES * N_CH, -1)), torch.from_numpy(y.astype(np.float32))


def loss_fn(out, y, slope):
    """Centred residual + slope error of the mean; with a second channel the Gaussian NLL of the step around the
    (detached) mean step, scale-free, so smooth silicon counts as much as tall edges."""
    pred = out[:, 0]
    r = pred - y
    r = r - r.mean(dim=1, keepdim=True)
    loss = (r ** 2).mean() + slope * (torch.diff(r, dim=1) ** 2).mean()
    if out.shape[1] == 2:
        dev = torch.diff(y, dim=1) - torch.diff(pred, dim=1).detach()
        logv = out[:, 1, 1:]
        loss = loss + 0.1 * (logv + dev ** 2 / torch.exp(logv).clamp_min(1e-12)).mean()
    return loss


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--slope", type=float, default=10.0)
    ap.add_argument("--val-seeds", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rec, ideal, val = load(a.data, a.val_seeds)
    tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    print(f"{len(rec)} scans ({len(tr)} train, {len(va)} validation) loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    dev = torch.device("cuda")
    torch.manual_seed(0)
    net = make_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    rng, vrng = np.random.default_rng(0), np.random.default_rng(1)
    vx, vy = zip(*[batch(rec, ideal, va, vrng, 256) for _ in range(8)])

    def validate():
        net.eval()
        with torch.no_grad():
            got = [loss_fn(net(x.to(dev)), y.to(dev), a.slope).item() for x, y in zip(vx, vy)]
            zero = [loss_fn(torch.zeros_like(y)[:, None], y, a.slope).item() for y in vy]
        net.train()
        return float(np.mean(got)), float(np.mean(zero))

    best = np.inf
    for step in range(1, a.steps + 1):
        x, y = batch(rec, ideal, tr, rng, a.batch)
        loss = loss_fn(net(x.to(dev, non_blocking=True)), y.to(dev, non_blocking=True), a.slope)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == a.steps:
            v, z = validate()
            if v < best:
                best = v
                torch.save(net.state_dict(), a.out / "best.pt")
            torch.save(net.state_dict(), a.out / "last.pt")
            print(f"step {step}: train {loss.item():.4f}, validation {v:.4f} (no change {z:.4f}, ratio {v / z:.3f}), "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
