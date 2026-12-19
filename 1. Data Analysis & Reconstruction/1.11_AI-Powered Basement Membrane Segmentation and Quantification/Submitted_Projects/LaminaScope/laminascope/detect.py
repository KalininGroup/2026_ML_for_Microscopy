"""Automatic detection of the basal lamina: a small U-Net, and the code to train it.

Detection only has to say roughly *where* the lamina runs; all measurements are made afterwards on the
original image. No trained weights ship with this draft: until ``train`` has been run, the app works from
an annotation that comes with the file or from a band painted by the user.

Training choices that follow from this data set:
* every image is brought to one physical scale (``work_nm`` per pixel) because the files range from 2.5 to
  25.7 nm per pixel;
* the annotation marks some membranes, not all of them, so pixels away from a stroke are *unknown*, not
  background. The loss counts them at a low weight and ignores a margin around each stroke;
* images are split by tissue region, not by file: Os80_IIb_11 and Os80_IIb_17 show the same place at two
  magnifications and must stay in the same fold.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from scipy import ndimage as ndi

WORK_NM = 6.0
GROUPS = [["Os80_IIb_11", "Os80_IIb_17"]]          # same tissue region: never split across folds


def _torch():
    import torch
    return torch


def build_unet(base: int = 24):
    torch = _torch()
    nn = torch.nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            c = [base, base * 2, base * 4, base * 8]
            self.d0, self.d1, self.d2, self.d3 = block(1, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])
            self.u2, self.u1, self.u0 = block(c[3] + c[2], c[2]), block(c[2] + c[1], c[1]), block(c[1] + c[0], c[0])
            self.out = nn.Conv2d(c[0], 1, 1)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            up = lambda a, ref: torch.nn.functional.interpolate(a, size=ref.shape[-2:], mode="bilinear", align_corners=False)
            x0 = self.d0(x)
            x1 = self.d1(self.pool(x0))
            x2 = self.d2(self.pool(x1))
            x3 = self.d3(self.pool(x2))
            y = self.u2(torch.cat([up(x3, x2), x2], 1))
            y = self.u1(torch.cat([up(y, x1), x1], 1))
            y = self.u0(torch.cat([up(y, x0), x0], 1))
            return self.out(y)

    return UNet()


def to_work_scale(img: np.ndarray, px_nm: float, work_nm: float = WORK_NM, order: int = 1) -> np.ndarray:
    z = px_nm / work_nm
    a = np.asarray(img, np.float32)
    if z < 1 and order > 0:
        a = ndi.gaussian_filter(a, 0.4 / z)
    return ndi.zoom(a, z, order=order)


def normalise(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, (1, 99))
    return ((np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) - 0.5) / 0.25).astype(np.float32)


class Detector:
    """A trained network. ``predict`` returns a probability map on the original pixel grid."""

    def __init__(self, checkpoint: str):
        torch = _torch()
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.work_nm = float(ck.get("work_nm", WORK_NM))
        self.model = build_unet(int(ck.get("base", 24)))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.info = {k: v for k, v in ck.items() if k != "state_dict"}

    def predict(self, image: np.ndarray, px_nm: float, tile: int = 384, progress=None) -> np.ndarray:
        torch = _torch()
        x = normalise(to_work_scale(image, px_nm, self.work_nm))
        H, W = x.shape
        ph, pw = max(0, tile - H), max(0, tile - W)
        x = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
        step = tile // 2
        ys = sorted(set(list(range(0, x.shape[0] - tile, step)) + [x.shape[0] - tile]))
        xs = sorted(set(list(range(0, x.shape[1] - tile, step)) + [x.shape[1] - tile]))
        w1 = np.sin(np.linspace(0, np.pi, tile + 2)[1:-1]) ** 2 + 1e-3
        wt = np.outer(w1, w1).astype(np.float32)
        acc, den = np.zeros(x.shape, np.float32), np.zeros(x.shape, np.float32)
        todo = [(y, xx) for y in ys for xx in xs]
        dev = next(self.model.parameters()).device
        with torch.no_grad():
            for i, (y, xx) in enumerate(todo):
                t = torch.from_numpy(x[y:y + tile, xx:xx + tile])[None, None].to(dev)
                pr = torch.sigmoid(self.model(t))[0, 0].cpu().numpy()
                acc[y:y + tile, xx:xx + tile] += pr * wt
                den[y:y + tile, xx:xx + tile] += wt
                if progress:
                    progress("detecting", (i + 1) / len(todo))
        prob = (acc / np.maximum(den, 1e-6))[:H, :W]
        zy, zx = image.shape[0] / prob.shape[0], image.shape[1] / prob.shape[1]
        return ndi.zoom(prob, (zy, zx), order=1)


def default_checkpoint() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "detector.pt")


def load_default() -> Detector | None:
    path = default_checkpoint()
    return Detector(path) if os.path.exists(path) else None


# ----------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------
def training_targets(mask: np.ndarray, work_nm: float):
    """(target, weight). Stroke pixels are positives; a margin around them is ignored; everything else is
    'unknown' and counts as background at a low weight."""
    near = ndi.binary_dilation(mask, iterations=max(1, int(round(40.0 / work_nm))))
    weight = np.where(mask, 1.0, np.where(near, 0.0, 0.15)).astype(np.float32)
    return mask.astype(np.float32), weight


def make_folds(names: list[str], k: int = 4, seed: int = 0) -> list[list[str]]:
    groups, used = [], set()
    for g in GROUPS:
        # annotated files carry a suffix ("Os80_IIb_11_Basallamina"), so match on the region prefix
        members = [n for n in names if any(n == p or n.startswith(p + "_") for p in g)]
        if members:
            groups.append(members)
            used.update(members)
    groups += [[n] for n in names if n not in used]
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    folds = [[] for _ in range(min(k, len(groups)))]
    for i, g in enumerate(sorted(groups, key=len, reverse=True)):
        folds[i % len(folds)].extend(g)
    return folds


def centreline_f1(prob: np.ndarray, mask: np.ndarray, px_nm: float, tol_nm: float = 50.0, thr: float = 0.5) -> dict:
    """Agreement of the predicted and the annotated centre lines within a tolerance in nm. Recall is the
    meaningful half: the annotation is incomplete, so 'false' positives may be real, unmarked membrane."""
    from .trace import skeletonize
    sp, st = skeletonize(prob > thr), skeletonize(mask)
    if not st.any():
        return {"recall": float("nan"), "precision": float("nan"), "f1": float("nan")}
    tol = tol_nm / px_nm
    rec = float((ndi.distance_transform_edt(~sp)[st] <= tol).mean()) if sp.any() else 0.0
    pre = float((ndi.distance_transform_edt(~st)[sp] <= tol).mean()) if sp.any() else 0.0
    return {"recall": rec, "precision": pre, "f1": 2 * rec * pre / max(rec + pre, 1e-9)}


def train(samples: list[dict], out_path: str, iters: int = 3000, tile: int = 256, batch: int = 4, base: int = 24,
          lr: float = 1e-3, work_nm: float = WORK_NM, seed: int = 0, log=print, time_limit_s: float | None = None,
          device: str | None = None) -> dict:
    """``samples``: dicts with ``image`` (uint8), ``mask`` (bool), ``px_nm``, ``name``."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = []
    for s in samples:
        img = normalise(to_work_scale(s["image"], s["px_nm"], work_nm))
        m = to_work_scale(s["mask"].astype(np.float32), s["px_nm"], work_nm, order=1) > 0.5
        tgt, wgt = training_targets(m, work_nm)
        pad = [(0, max(0, tile - img.shape[0])), (0, max(0, tile - img.shape[1]))]
        data.append((np.pad(img, pad, mode="reflect"), np.pad(tgt, pad), np.pad(wgt, pad), np.argwhere(m)))
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_unet(base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=iters, pct_start=0.1)
    t0, losses = time.time(), []
    for it in range(iters):
        xb, yb, wb = [], [], []
        for _ in range(batch):
            img, tgt, wgt, pos = data[rng.integers(len(data))]
            H, W = img.shape
            if len(pos) and rng.random() < 0.7:
                cy, cx = pos[rng.integers(len(pos))]
                y = int(np.clip(cy - tile // 2 + rng.integers(-tile // 4, tile // 4 + 1), 0, H - tile))
                x = int(np.clip(cx - tile // 2 + rng.integers(-tile // 4, tile // 4 + 1), 0, W - tile))
            else:
                y, x = int(rng.integers(0, H - tile + 1)), int(rng.integers(0, W - tile + 1))
            a, b, c = (v[y:y + tile, x:x + tile] for v in (img, tgt, wgt))
            k = int(rng.integers(4))
            a, b, c = np.rot90(a, k), np.rot90(b, k), np.rot90(c, k)
            if rng.random() < 0.5:
                a, b, c = a[:, ::-1], b[:, ::-1], c[:, ::-1]
            a = a * rng.uniform(0.8, 1.25) + rng.uniform(-0.3, 0.3) + rng.normal(0, rng.uniform(0, 0.15), a.shape)
            xb.append(a.astype(np.float32)); yb.append(b); wb.append(c)
        x = torch.from_numpy(np.ascontiguousarray(np.stack(xb)))[:, None].to(dev)
        y = torch.from_numpy(np.ascontiguousarray(np.stack(yb)))[:, None].to(dev)
        w = torch.from_numpy(np.ascontiguousarray(np.stack(wb)))[:, None].to(dev)
        logit = model(x)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, y, weight=w * (1 + 4 * y), reduction="sum") / w.sum().clamp(min=1)
        pr = torch.sigmoid(logit) * (w > 0)
        dice = 1 - (2 * (pr * y).sum() + 1) / ((pr * w).sum() + y.sum() + 1)
        loss = bce + dice
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss))
        if (it + 1) % 50 == 0 or it == 0:
            log(json.dumps({"iter": it + 1, "loss": round(float(np.mean(losses[-50:])), 4),
                            "sec_per_iter": round((time.time() - t0) / (it + 1), 3)}))
        if time_limit_s and time.time() - t0 > time_limit_s:
            break
    info = {"work_nm": work_nm, "base": base, "iters": it + 1, "train_names": [s["name"] for s in samples],
            "sec_per_iter": (time.time() - t0) / (it + 1), "final_loss": float(np.mean(losses[-50:])),
            "device": str(dev)}
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, **info}, out_path)
    info["model"] = model
    return info


def training_summary() -> str:
    """One paragraph on how the installed detector did on images it was not trained on, read from the files
    the training script writes next to the model. Empty when there is nothing to report."""
    folder = os.path.dirname(default_checkpoint())
    folds = []
    try:
        with open(os.path.join(folder, "training_report.json")) as f:
            folds = json.load(f).get("folds", [])
    except (OSError, ValueError):
        pass
    if not folds:
        import glob
        for path in sorted(glob.glob(os.path.join(folder, "cv_fold_*.json"))):
            try:
                with open(path) as f:
                    folds.append(json.load(f))
            except (OSError, ValueError):
                pass
    scores = [s for fold in folds for s in fold.get("scores", {}).values() if s.get("recall") == s.get("recall")]
    if not scores:
        return ""
    rec, pre = [s["recall"] for s in scores], [s["precision"] for s in scores]
    return (f"Detector check on {len(scores)} held-out images ({len(folds)} folds): it found "
            f"{100 * float(np.mean(rec)):.0f} % of the annotated centre line within 50 nm (worst image "
            f"{100 * min(rec):.0f} %). {100 * float(np.mean(pre)):.0f} % of what it marked lies on an annotation; "
            "the rest is either wrong or membrane the annotator did not mark, which this check cannot tell apart. "
            "Those figures are for the raw output at 0.5. The app then keeps only long, thin shapes above the "
            "'Strictness' value, which removes most blobs but also some true lamina. Treat a detection as a "
            "first guess and correct it with Paint / Erase. All images are from one specimen.")


DEFAULT_STRICTNESS = 0.85


def clean_detection(prob: np.ndarray, px_nm: float, strictness: float = DEFAULT_STRICTNESS,
                    max_width_nm: float = 260.0, min_length_nm: float = 700.0, shape_filter: bool = True) -> np.ndarray:
    """Turn a probability map into a band mask, keeping only what is shaped like a lamina: thin and long.

    Thick blobs are cut out, then pieces that are too short for their width are dropped. This uses shape
    only; it cannot tell a basal lamina from another long thin dark structure such as a cell membrane.
    """
    mask = prob > strictness
    if not mask.any() or not shape_filter:
        return mask
    r = max(2, int(round(max_width_nm / px_nm / 2)))
    dist = ndi.distance_transform_edt(mask)
    thick = dist > r
    if thick.any():
        mask = mask & ~(ndi.distance_transform_edt(~thick) <= r + 1)
        dist = ndi.distance_transform_edt(mask)
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    idx = np.arange(1, n + 1)
    area = ndi.sum(mask, lab, idx)
    half = np.maximum(ndi.maximum(dist, lab, idx), 1.0)
    length_nm = area / (1.5 * half) * px_nm            # a band of half-width h has area of about 1.5 h per unit length
    keep = np.zeros(n + 1, bool)
    keep[1:] = (length_nm >= min_length_nm) & (length_nm >= 5.0 * 2.0 * half * px_nm)
    return keep[lab]
