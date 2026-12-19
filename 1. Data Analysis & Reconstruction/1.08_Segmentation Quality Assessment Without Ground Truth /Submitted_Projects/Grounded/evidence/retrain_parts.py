# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "torch", "scipy", "tifffile", "imagecodecs"]
# ///
"""Helper components for retrain.py, covering the U-Net architecture, training loop, and single-mask selection. Scoring uses judge v7's single-mask checks, which match the previous version used for the saved run."""
from __future__ import annotations

import csv
import pathlib
import sys
from collections import defaultdict

import numpy as np
import scipy.ndimage as ndi
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "shared/app"))

import guards  # noqa: E402
from mask_inbox.judge.v7 import lamella  # noqa: E402

SWEEP_CACHE = REPO / "data/_work/sweep_lamella"
RAW_FIBSEM = REPO / "data/fibsem"


def _perm(img_id: str) -> np.ndarray:
    return np.random.default_rng(int(img_id[4:]) * 7919 + 13).permutation(4)


def load_dev_lamella(only_ids: list[str] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray, int, np.ndarray]]:
    """Loads dev-only lamella (img_512x768 float32 [0,1], proofread_512x768 int64, bits, thumb_64x48)."""
    fold_map = guards.lamella_fold_map()
    ids = sorted(only_ids) if only_ids is not None else sorted(fold_map.keys())
    guards.assert_no_holdout(ids, "closed_loop_lamella:load")

    key = {r["image_id"]: r for r in csv.DictReader(open(RAW_FIBSEM / "key.csv"))}
    rows = {r["image_id"]: r for r in csv.DictReader(open(RAW_FIBSEM / "data.csv"))}
    out = {}
    for i in ids:
        cpath = SWEEP_CACHE / f"{i}.npz"
        if cpath.exists():
            z = np.load(cpath)
            roles = np.array([key[i][s] for s in "ABCD"])[_perm(i)]
            p = int(np.flatnonzero(roles == "proofread")[0])
            img = z["img"].astype(np.float32)
            lab = z["L"][:, p].reshape(512, 768).astype(np.int64)
            bits = int(z["bits"])
        else:
            raw = tifffile.imread(RAW_FIBSEM / rows[i]["image"])
            if raw.ndim == 3:
                raw = raw[..., 0]
            bits = 16 if (raw.dtype == np.uint16 or float(raw.max()) > 255.0) else 8
            raw_f = raw.astype(np.float32)
            h, w = (raw_f.shape[0] // 2) * 2, (raw_f.shape[1] // 2) * 2
            im_h = raw_f[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3))
            lo, hi = np.percentile(im_h, [1, 99])
            img = np.clip((im_h - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
            slot = {key[i][s]: s for s in "ABCD"}["proofread"]
            lab_full = tifffile.imread(RAW_FIBSEM / rows[i][f"label_{slot}"])
            if lab_full.ndim == 3:
                lab_full = lab_full[..., 0]
            lab = lab_full[:h:2, :w:2].astype(np.int64)
        # Unsupervised 48x64 thumbnail for scene grouping (zero labels!)
        th = img.reshape(48, img.shape[0] // 48 if img.shape[0] % 48 == 0 else 1, -1).mean(1) if False else ndi.zoom(img, (48 / img.shape[0], 64 / img.shape[1]), order=1).ravel().astype(np.float32)
        th = (th - th.mean()) / (th.std() + 1e-6)
        out[i] = (img, lab, bits, th)
    return out


def make_net(base: int, pools: list[int], device: torch.device) -> nn.Module:
    net = UNet(2, base, pools).to(device)
    net.out = nn.Conv2d(base, 5, 1).to(device)
    return net


def sample_batch(items: list[tuple[np.ndarray, np.ndarray]], rng: np.random.Generator, bs: int, crop: int, device: torch.device):
    X, Y = [], []
    for _ in range(bs):
        img, lab = items[rng.integers(len(items))]
        h, w = img.shape
        c = min(crop, h, w)
        y0, x0 = int(rng.integers(h - c + 1)), int(rng.integers(w - c + 1))
        a = img[y0 : y0 + c, x0 : x0 + c].copy()
        b = lab[y0 : y0 + c, x0 : x0 + c].copy()
        if rng.random() < 0.5:
            a, b = a[:, ::-1].copy(), b[:, ::-1].copy()
        a = np.clip(a * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1) + rng.normal(0, 0.02, a.shape), 0.0, 1.0).astype(np.float32)
        X.append(a)
        Y.append(b)
    return torch.from_numpy(np.stack(X))[:, None].to(device), torch.from_numpy(np.stack(Y)).to(device)


def train_model(
    net: nn.Module,
    init_items: list[tuple[np.ndarray, np.ndarray]],
    new_items: list[tuple[np.ndarray, np.ndarray]] | None,
    steps: int,
    lr: float,
    bs: int,
    crop: int,
    seed: int,
    device: torch.device,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 2))
    use_amp = device.type == "cuda"
    net.train()
    losses = []
    first_grad = 0.0
    for st in range(steps):
        if new_items:
            bs_new = bs // 2
            bs_old = bs - bs_new
            x1, y1 = sample_batch(init_items, rng, bs_old, crop, device)
            x2, y2 = sample_batch(new_items, rng, bs_new, crop, device)
            x, y = torch.cat([x1, x2], 0), torch.cat([y1, y2], 0)
        else:
            x, y = sample_batch(init_items, rng, bs, crop, device)
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast("cuda", torch.bfloat16):
                lo = F.cross_entropy(net(x).float(), y)
        else:
            lo = F.cross_entropy(net(x), y)
        lo.backward()
        if st == 0:
            gn = sum(float(p.grad.detach().norm().item() ** 2) for p in net.parameters() if p.grad is not None) ** 0.5
            first_grad = gn
        opt.step()
        sch.step()
        losses.append(float(lo.item()))
    n_win = max(1, min(25, len(losses) // 5))
    return float(np.mean(losses[:n_win])), float(np.mean(losses[-n_win:])), first_grad


@torch.no_grad()
def predict_all(net: nn.Module, data: dict, ids: list[str], device: torch.device) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    net.eval()
    preds, entropies = {}, {}
    use_amp = device.type == "cuda"
    for i in ids:
        img = data[i][0]
        x = torch.from_numpy(np.ascontiguousarray(img))[None, None].to(device)
        if use_amp:
            with torch.autocast("cuda", torch.bfloat16):
                lg = net(x).float()
        else:
            lg = net(x)
        probs = F.softmax(lg, dim=1)[0]
        pred = probs.argmax(0).cpu().numpy().astype(np.uint8)
        # Predictive entropy as a free auxiliary localization map for patch-correction simulation
        ent = (-(probs * torch.log(probs.clamp_min(1e-7))).sum(0) / np.log(5.0)).cpu().numpy().astype(np.float32)
        preds[i] = pred
        entropies[i] = ent
    return preds, entropies


def eval_predictions(preds: dict[str, np.ndarray], data: dict, val_ids: list[str], seq_map: dict[str, str]) -> dict:
    per_img_err, per_img_miou = {}, {}
    per_seq_errs = defaultdict(list)
    for i in val_ids:
        pred = preds[i]
        gt = data[i][1]
        err = float((pred != gt).mean())
        per_img_err[i] = err
        per_seq_errs[seq_map[i]].append(err)
        ious = []
        for c in (1, 2, 3, 4):
            p_c, g_c = (pred == c), (gt == c)
            u = int((p_c | g_c).sum())
            if u > 0:
                ious.append(int((p_c & g_c).sum()) / u)
        per_img_miou[i] = float(np.mean(ious)) if ious else 1.0
    seq_means = {s: float(np.mean(v)) for s, v in per_seq_errs.items()}
    seq_arr = np.array(list(seq_means.values()))
    return {
        "img_err": float(np.mean(list(per_img_err.values()))),
        "seq_err": float(seq_arr.mean()),
        "worst_decile_seq_err": float(np.percentile(seq_arr, 90)),
        "fg_miou": float(np.mean(list(per_img_miou.values()))),
        "per_seq_err": seq_means,
    }


def score_alone(data: dict, preds: dict[str, np.ndarray], stream_ids: list[str]) -> dict[str, float]:
    """The score of the judge for one mask alone. No answer is used."""
    scores = {}
    for i in stream_ids:
        img = data[i][0]
        pred = preds[i]
        res = lamella.few(img, [pred])
        scores[i] = float(res["masks"][0]["rank_score"])
    return scores


def cluster_scenes_unsupervised(data: dict, stream_ids: list[str], r_thresh: float = 0.85) -> dict[str, int]:
    """Unsupervised thumbnail Pearson correlation connected components (zero labels, exact app/split rule)."""
    n = len(stream_ids)
    T = np.stack([data[i][3] for i in stream_ids], axis=0)  # already z-scored
    corr = (T @ T.T) / T.shape[1]
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(n):
        for b in range(a + 1, n):
            if corr[a, b] >= r_thresh:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
    roots = {}
    out = {}
    for idx, img_id in enumerate(stream_ids):
        r = find(idx)
        if r not in roots:
            roots[r] = len(roots)
        out[img_id] = roots[r]
    return out


def select_diverse_worst(stream_ids: list[str], scores: dict[str, float], scenes: dict[str, int], k: int) -> list[str]:
    """Pick worst-scoring image per distinct unsupervised scene first, then next-worst round-robin."""
    by_scene = defaultdict(list)
    for i in sorted(stream_ids, key=lambda x: (scores[x], x)):
        by_scene[scenes[i]].append(i)
    picked = []
    used = set()
    # Round-robin across scenes ordered by each scene's worst remaining score
    while len(picked) < k:
        avail = [sc for sc, items in by_scene.items() if any(x not in used for x in items)]
        if not avail:
            break
        avail.sort(key=lambda sc: min(scores[x] for x in by_scene[sc] if x not in used))
        for sc in avail:
            if len(picked) >= k:
                break
            nxt = next(x for x in by_scene[sc] if x not in used)
            picked.append(nxt)
            used.add(nxt)
    return picked[:k]



class Block(nn.Module):
    def __init__(s, i, o, d):
        super().__init__()
        C, N = (nn.Conv2d, nn.InstanceNorm2d) if d == 2 else (nn.Conv3d, nn.InstanceNorm3d)
        s.f = nn.Sequential(C(i, o, 3, padding=1), N(o, affine=True), nn.LeakyReLU(0.1, True), C(o, o, 3, padding=1), N(o, affine=True), nn.LeakyReLU(0.1, True))

    def forward(s, x):
        return s.f(x)


class UNet(nn.Module):
    def __init__(s, d, base, pools):
        super().__init__()
        s.d, s.pools = d, pools
        ch = [base * 2 ** i for i in range(len(pools) + 1)]
        s.enc = nn.ModuleList([Block(1 if i == 0 else ch[i - 1], ch[i], d) for i in range(len(ch))])
        s.dec = nn.ModuleList([Block(ch[i] + ch[i + 1], ch[i], d) for i in range(len(ch) - 1)])
        s.out = (nn.Conv2d if d == 2 else nn.Conv3d)(ch[0], 1, 1)

    def forward(s, x):
        skips = []
        for i, e in enumerate(s.enc):
            x = e(x)
            if i < len(s.pools):
                skips.append(x)
                x = (F.max_pool2d if s.d == 2 else F.max_pool3d)(x, s.pools[i])
        for i in reversed(range(len(s.pools))):
            x = F.interpolate(x, size=skips[i].shape[2:], mode="nearest")
            x = s.dec[i](torch.cat([x, skips[i]], 1))
        return s.out(x)
