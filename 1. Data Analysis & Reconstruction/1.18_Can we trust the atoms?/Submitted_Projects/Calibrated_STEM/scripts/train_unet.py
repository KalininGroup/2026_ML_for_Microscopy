"""Train the U-Net.

--task heatmap : direct atom model. Inputs: the 10 000 noisy procedural *training-archive*
                 images (dataset.pkl). Target: the archive's Gaussian column heatmap (/max).
                 Early stopping on a 5 % hold-out of the training archive. Never sees ladder
                 or experimental images.
--task denoise : noise2clean denoiser. Inputs/targets: ladder *validation* scenes only
                 (noisy variant -> noise-free base image, rescaled to the variant's mean),
                 plus extra Poisson re-noising of the clean base at random gains. Early
                 stopping on 16 held-out validation scenes (grouped, never variants).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from trustatoms.data import ROOT
from trustatoms.unet import UNet


def dihedral(x, k, flip):
    x = np.rot90(x, k, axes=(-2, -1))
    return np.flip(x, -1) if flip else x


def heatmap_data():
    prep = ROOT / "data" / "prepared"
    X = np.load(prep / "train_images.npy", mmap_mode="r")
    Y = np.load(prep / "train_gaussian_ground_truths.npy", mmap_mode="r")
    n = len(X)
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    hold = idx[: n // 20]
    train = idx[n // 20 :]
    return X, Y, train, hold


def norm(img):
    lo, hi = np.percentile(img, [1, 99])
    # guard: at very low dose the 99th percentile can equal the 1st (mostly-zero counts)
    s = max(hi - lo, 0.05 * (float(np.max(img)) - lo), 1e-6)
    return (img - lo) / s, lo, s


def denoise_data():
    from atoms_challenge.data import split_for_group
    from atoms_challenge.restricted_pickle import load

    with open(ROOT / "data" / "raw" / "simulated_SSIM_test_set.pkl", "rb") as fh:
        d = load(fh, allow_pandas=True)
    val = [i for i in range(500) if split_for_group(f"particlelocseg-ladder-{i:05d}") == "validation"]
    rng = np.random.default_rng(1)
    rng.shuffle(val)
    hold, train = val[:16], val[16:]

    def pack(ids):
        clean = np.stack([np.asarray(d["images"][i], np.float32) for i in ids])
        noisy = np.stack([np.stack([np.asarray(v, np.float32) for v in d["benchmark_sets"][i]]) for i in ids])
        return clean, noisy

    return pack(train), pack(hold), {"train_scenes": sorted(train), "hold_scenes": sorted(hold)}


def batch_heatmap(X, Y, ids, rng):
    xs, ys = [], []
    for i in ids:
        x, _, _ = norm(np.asarray(X[i], np.float32))
        y = np.asarray(Y[i], np.float32) / 0.3989
        k, f = rng.integers(4), rng.integers(2)
        # mild contrast augmentation (gamma) for transfer robustness
        if rng.random() < 0.5:
            g = rng.uniform(0.8, 1.25)
            x = np.sign(x) * np.abs(x) ** g
        xs.append(dihedral(x, k, f).copy())
        ys.append(dihedral(y, k, f).copy())
    return torch.from_numpy(np.stack(xs).astype(np.float32))[:, None], torch.from_numpy(np.stack(ys).astype(np.float32))[:, None]


def batch_denoise(clean, noisy, ids, rng):
    xs, ys = [], []
    for i in ids:
        c = clean[i]
        if rng.random() < 0.6:
            n = noisy[i][rng.integers(noisy.shape[1])]
        else:  # Poisson re-noising at a random gain (log-uniform), as fitted on val pairs
            lam = np.exp(rng.uniform(np.log(0.15), np.log(20)))
            n = rng.poisson(np.maximum(c * 1.12, 0) * lam).astype(np.float32) / lam
        k_scale = n.mean() / max(c.mean(), 1e-12)
        x, lo, s = norm(n)
        y = (c * k_scale - lo) / s
        k, f = rng.integers(4), rng.integers(2)
        xs.append(dihedral(x, k, f).copy())
        ys.append(dihedral(y, k, f).copy())
    return torch.from_numpy(np.stack(xs).astype(np.float32))[:, None], torch.from_numpy(np.stack(ys).astype(np.float32))[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["heatmap", "denoise"], required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(args.base, args.depth, args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    info = {}
    if args.task == "heatmap":
        X, Y, train, hold = heatmap_data()
        get = lambda ids: batch_heatmap(X, Y, ids, rng)
        hold_ids = hold[:256]
    else:
        (ct, nt), (ch, nh), info = denoise_data()
        train = np.arange(len(ct))
        get = lambda ids: batch_denoise(ct, nt, ids, rng)
        hold_rng = np.random.default_rng(123)
        hb = [batch_denoise(ch, nh, [i], hold_rng) for i in range(len(ch)) for _ in range(12)]
        hold_x = torch.cat([b[0] for b in hb]); hold_y = torch.cat([b[1] for b in hb])
    if args.task == "heatmap":
        hold_rng = np.random.default_rng(123)
        hold_x, hold_y = batch_heatmap(X, Y, hold_ids, hold_rng)
    out = Path(args.out or ROOT / "checkpoints" / f"unet_{args.task}_s{args.seed}.pt")
    out.parent.mkdir(exist_ok=True)
    best, log = np.inf, []
    scaler = torch.amp.GradScaler()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        ids = rng.choice(train, args.batch, replace=len(train) < args.batch)
        x, y = get(ids)
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev, dtype=torch.float16):
            pred = model(x)
        loss = F.mse_loss(pred.float(), y)
        if args.task == "heatmap":  # emphasise peaks without ignoring background
            loss = loss + 2 * F.mse_loss(pred.float() * (y > 0.1), y * (y > 0.1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                hl = 0.0
                for j in range(0, len(hold_x), 64):
                    p = model(hold_x[j : j + 64].to(dev))
                    hl += F.mse_loss(p, hold_y[j : j + 64].to(dev), reduction="sum").item()
                hl /= hold_y.numel()
            log.append({"step": step, "train_loss": float(loss.item()), "hold_mse": hl, "t": time.time() - t0})
            print(json.dumps(log[-1]), flush=True)
            if hl < best:
                best = hl
                torch.save({"state": model.state_dict(), "cfg": {**vars(args), "task": args.task, "best_hold_mse": hl, "step": step, **info}}, out)
    (out.with_suffix(".log.json")).write_text(json.dumps(log, indent=1))
    print("best", best, "saved", out)


if __name__ == "__main__":
    main()
