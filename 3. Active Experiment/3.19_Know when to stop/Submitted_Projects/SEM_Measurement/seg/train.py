"""Trains the U-Net ensemble members for one or more sets of specimens.

Rule 1: only images/masks from the indicated training specimens are loaded.

Usage (from the root):
    python seg/train.py --config subset_v1                      # all train_sets in the config
    python seg/train.py --config subset_v1 --train AsCast Q980_0h_WC --seeds 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reliable_sem.core import Dataset  # noqa: E402
from seg.common import ROOT, VIEWS, build_model, load_config, member_paths, train_set_tag  # noqa: E402


def _item(raw_uint8, mask, name):
    """uint8 image + 1/99 percentiles of the FULL image; normalized per patch
    (identical to normalizing the whole image and then cropping)."""
    lo, hi = np.percentile(raw_uint8, [1, 99])
    return {"img": raw_uint8, "lo": float(lo), "hi": float(max(hi - lo, 1e-6) + lo), "msk": mask, "name": name}


def load_training_pairs(specimens, source="starter_subset"):
    """Training items ONLY from the given specimens (rule 1).

    starter_subset: the 4 views (1024 crop) of the starter ROIs.
    full: all full-frame acquisitions of the HCCI dataset (data/full), filtering by Sample.
    """
    items = []
    if source == "starter_subset":
        ds = Dataset(ROOT / "starter/data/processed")
        regions = [r for r in ds.regions if r["specimen"] in specimens]
        assert regions and {r["specimen"] for r in regions} == set(specimens)
        for r in regions:
            m = ds.label(r["roi"])
            for v in VIEWS:
                items.append(_item(ds.image(r["roi"], v), m, f"{r['roi']}__{v}"))
    elif source == "full":
        import pandas as pd
        idx = pd.read_csv(ROOT / "data/full/index.csv")
        idx = idx[idx.Sample.isin(specimens)]
        assert set(idx.Sample) == set(specimens)
        labels = {reg: np.load(ROOT / f"data/full/labels/{reg}.npy") for reg in idx.region.unique()}
        for row in idx.itertuples():
            items.append(_item(np.load(ROOT / f"data/full/images/{row.file_id}.npy"), labels[row.region],
                               f"{row.region}__{row.file_id}"))
    else:
        raise ValueError(source)
    return items


def gaussian_blur(x, sigma):
    k = int(2 * round(3 * sigma) + 1)
    t = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-(t**2) / (2 * sigma**2))
    g = g / g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1))


def sample_batch(pairs, cfg, rng, device):
    P, A = cfg["patch"], cfg["augment"]
    xs, ys = [], []
    for _ in range(cfg["batch"]):
        it = pairs[rng.integers(len(pairs))]
        img, msk = it["img"], it["msk"]
        scale = rng.uniform(*A["scale_range"]) if rng.random() < A["scale_p"] else 1.0
        src = int(round(P * scale))
        src = min(src, img.shape[0], img.shape[1])
        y0, x0 = rng.integers(img.shape[0] - src + 1), rng.integers(img.shape[1] - src + 1)
        patch = (img[y0:y0 + src, x0:x0 + src].astype(np.float32) - it["lo"]) / (it["hi"] - it["lo"])
        xi = torch.from_numpy(np.clip(patch, 0, 1))[None, None]
        yi = torch.from_numpy(msk[y0:y0 + src, x0:x0 + src].astype(np.float32))[None, None]
        if src != P:
            xi = F.interpolate(xi, size=(P, P), mode="bilinear", align_corners=False)
            yi = (F.interpolate(yi, size=(P, P), mode="bilinear", align_corners=False) > 0.5).float()
        if A["dihedral"]:
            k = int(rng.integers(4))
            xi, yi = torch.rot90(xi, k, (2, 3)), torch.rot90(yi, k, (2, 3))
            if rng.random() < 0.5:
                xi, yi = torch.flip(xi, (3,)), torch.flip(yi, (3,))
        xs.append(xi)
        ys.append(yi)
    x = torch.cat(xs).to(device)
    y = torch.cat(ys).to(device)
    # Per-sample intensity augmentations (simulate different dwell/detector/contrast).
    B = x.shape[0]
    g = torch.from_numpy(np.exp(rng.uniform(np.log(A["gamma_range"][0]), np.log(A["gamma_range"][1]), B))).float().to(device)
    x = x.clamp(0, 1) ** g.view(B, 1, 1, 1)
    c = torch.from_numpy(1 + rng.uniform(-A["contrast_jitter"], A["contrast_jitter"], B)).float().to(device)
    b = torch.from_numpy(rng.uniform(-A["brightness_jitter"], A["brightness_jitter"], B)).float().to(device)
    x = (x - 0.5) * c.view(B, 1, 1, 1) + 0.5 + b.view(B, 1, 1, 1)
    for i in range(B):
        if rng.random() < A["blur_p"]:
            x[i:i + 1] = gaussian_blur(x[i:i + 1], float(rng.uniform(0.5, A["blur_sigma_max"])))
        if rng.random() < A["noise_p"]:
            x[i] += torch.randn_like(x[i]) * float(rng.uniform(0, A["noise_sigma_max"]))
    return x, y


def dice_loss(logits, y):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    return (1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()


def train_member(cfg, cfg_name, specimens, seed, pairs, out_path, device="cuda"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / warm) * 0.5 * (1 + np.cos(np.pi * it / cfg["iters"])))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
    t0, log = time.time(), []
    model.train()
    for it in range(cfg["iters"]):
        x, y = sample_batch(pairs, cfg, rng, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cfg["amp"]):
            logits = model(x)
        logits = logits.float()
        loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if it % 250 == 0 or it == cfg["iters"] - 1:
            log.append({"iter": it, "loss": float(loss), "sec": round(time.time() - t0, 1)})
            print(f"  [{train_set_tag(specimens)} s{seed}] it {it:5d} loss {float(loss):.4f} {time.time() - t0:6.0f}s", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg, "config_name": cfg_name,
                "train_specimens": sorted(specimens), "seed": seed,
                "train_items": [it["name"] for it in pairs], "log": log}, out_path)
    return log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="subset_v1")
    p.add_argument("--train", nargs="*", help="training specimens; by default all train_sets")
    p.add_argument("--seeds", nargs="*", type=int)
    p.add_argument("--force", action="store_true", help="retrain even if the weights exist")
    a = p.parse_args()
    cfg = load_config(a.config)
    sets = [a.train] if a.train else cfg["train_sets"]
    seeds = a.seeds if a.seeds is not None else cfg["seeds"]
    for specimens in sets:
        pairs = load_training_pairs(specimens, cfg.get("source", "starter_subset"))
        print(f"== {train_set_tag(specimens)}: {len(pairs)} training images", flush=True)
        for seed, path in zip(seeds, member_paths(a.config, specimens, seeds)):
            if path.exists() and not a.force:
                print(f"  already exists {path.relative_to(ROOT)}, skipping")
                continue
            log = train_member(cfg, a.config, specimens, seed, pairs, path)
            meta = path.with_suffix(".json")
            meta.write_text(json.dumps({"train_specimens": sorted(specimens), "seed": seed,
                                        "train_items": [it["name"] for it in pairs], "log": log}, indent=1))


if __name__ == "__main__":
    main()
