"""Sequential MPS training. Save plain arrays only."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from exchange import image, inputs, points
from model import Net

SITES = ("Se_outer", "In", "Se_center")
Y, X = np.mgrid[:256, :256]


def targets(group, pixel, multi):
    h = np.zeros((4 if multi else 1, 256, 256), "f")
    sig = 0.4 / pixel
    r = int(np.ceil(4 * sig))
    for atom in group:
        x, y = float(atom["x_px"]), float(atom["y_px"])
        i, j = round(y), round(x)
        if i < -r or j < -r or max(i, j) >= 256 + r:
            continue
        a = np.s_[max(i - r, 0) : i + r + 1, max(j - r, 0) : j + r + 1]
        g = np.exp(-((X[a] - x) ** 2 + (Y[a] - y) ** 2) / (2 * sig**2))
        h[0][a] = np.maximum(h[0][a], g)
        if multi:
            k = 1 + SITES.index(atom["site"])
            h[k][a] = np.maximum(h[k][a], g)
    return h


def data(folder, meta, multi):
    labels = points(folder / "labels.csv")
    x = np.stack([image(folder, m) for m in meta])
    y = np.stack(
        [targets(labels[m["image_id"]], float(m["pixel_A"]), multi) for m in meta]
    )
    return norm(x), y


def norm(x):
    return (x - x.mean((-1, -2), keepdims=True)) / (
        x.std((-1, -2), keepdims=True) + 1e-6
    )


def tensors(x, y):
    return [
        torch.from_numpy(np.ascontiguousarray(z)).to("mps") for z in (x[:, None], y)
    ]


def loss_fn(p, y, version):
    mse = (p - y).square() * (1 + 4 * y)
    loss = mse[:, 0].mean()
    if version >= 3:
        loss = loss + 0.25 * mse[:, 1:].mean()
    if version >= 4:
        from displacement import displacement

        loss = loss + 0.01 * displacement(p[:, :1], y[:, :1])
    return loss


def train(folder, dest, version, seed, steps, synthetic):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t = time.monotonic()
    meta = inputs(folder)[:200]
    assert [m["image_id"] for m in meta] == list(map(str, range(200)))
    multi = version >= 3
    x, y = data(folder, meta, multi)
    net = Net(outputs=y.shape[1]).to("mps")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=1e-3, total_steps=steps, pct_start=0.05
    )
    if version:
        from augment import pool

        xa, ya = pool(synthetic, version, seed, folder.parent / "trainwarp")
    best = np.inf
    for step in range(1, steps + 1):
        ids = rng.choice(180, 4)
        a, b = x[ids], y[ids]
        if version:
            a[2:], b[2:] = (
                xa[(2 * step - 2) % len(xa) : (2 * step - 2) % len(xa) + 2],
                ya[(2 * step - 2) % len(ya) : (2 * step - 2) % len(ya) + 2],
            )
        for axis in (-1, -2):
            if rng.random() < 0.5:
                a, b = np.flip(a, axis), np.flip(b, axis)
        k = int(rng.integers(4))
        a, b = tensors(np.rot90(a, k, (-2, -1)), np.rot90(b, k, (-2, -1)))
        loss = loss_fn(net(a), b, version)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if step % 5 == 0:
            torch.mps.synchronize()
            torch.mps.empty_cache()
        if step % 50 == 0:
            print(
                step,
                float(loss.detach()),
                round(time.monotonic() - t, 2),
                torch.mps.driver_allocated_memory() // 10**6,
            )
        if step % 250 == 0 or step == steps:
            with torch.no_grad():
                vals = []
                for i in range(180, 200, 4):
                    vx, vy = tensors(x[i : i + 4], y[i : i + 4])
                    vals.append(float(loss_fn(net(vx)[:, :1], vy[:, :1], 0)))
                vl = np.mean(vals)
                if vl < best:
                    best = vl
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(
                        dest,
                        **{k: v.cpu().numpy() for k, v in net.state_dict().items()},
                    )
                print(
                    "validation",
                    step,
                    vl,
                    "best",
                    best,
                    "seconds",
                    time.monotonic() - t,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("version", type=int, choices=range(5))
    ap.add_argument("seed", type=int)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--synthetic", type=Path)
    train(**vars(ap.parse_args()))
