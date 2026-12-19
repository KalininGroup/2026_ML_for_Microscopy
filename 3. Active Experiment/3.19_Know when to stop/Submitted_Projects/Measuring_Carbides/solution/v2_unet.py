"""Version 2 (post-hoc, after v1's held-out result): shape-aware U-Net + shift-aware bound.

Why v2 exists. v1's pixel classifier was biased per specimen (AsCast -8 to -61 pp,
Q980_0h_WC +3 to +31 pp), and its uncertainty signals did not rank errors. The
training cross-fit alone already showed that (Spearman 0.03-0.08 for the pixel-level
signals), so v2 changes both parts. Every v2 choice is made from training specimens
only, but v2 was designed after v1's held-out numbers were seen: report it as post-hoc.

Measurement. One small U-Net (5 levels) at half resolution (2x2 mean pooling after the
starter's per-image percentile normalization). Input: 4 view channels + 4 "view
acquired" flags, so one network serves every view set; training drops views at random
(BSE-low always kept). Heavy intensity augmentation (gamma, contrast, noise, blur) to
push it toward morphology instead of grey level, plus random inversion of the BSE
channels so it cannot rely on "darkest = carbide" (v1 failed that way on AsCast, where
the darkest pixels are etched boundaries). Carbide is darker than matrix in BSE in all
12 regions; the inversion is an augmentation choice, not a physical claim.
Loss: BCE + soft Dice.

Reliability signals (image-only):
  tta    - std of the fraction over 4 flips (test-time augmentation)
  band   - share of pixels with 0.2 < p < 0.8
  spread - range of fractions over the nested view sets acquired so far
  nov    - novelty: distance from the image's mean-pooled bottleneck embedding to the
           nearest training-image embedding, in units of the training images' own
           leave-one-out nearest-neighbour distance (1 = as typical as training)
Bound: u = q * max(0.01, b0 + b1 * nov + b2 * (tta + band + spread)), b >= 0 by NNLS on
calibration rows; q = split-conformal 80% quantile of |err| / u_raw. Calibration rows
mix (i) cross-specimen predictions (train on one training specimen, predict the other:
domain shift) and (ii) same-specimen spatial hold-out (train on the top half of every
training image, predict the bottom half: no shift), so the fit can learn that novelty
means error. Policy and order rule are the same as v1.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import nnls

from know_when_to_stop import START, VIEWS, canon, cost_of, view_sets
from reliable_sem.core import Replay, normalize

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ITERS = 1500
BATCH = 8
CROP = 256
LR = 2e-3
WIDTHS = (16, 32, 64, 128, 256)
CONFORMAL_LEVEL = 0.8
TTA = ((False, False), (True, False), (False, True), (True, True))  # (flip_y, flip_x)


# --------------------------------------------------------------------- data ----


def half(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def prep_view(image):
    return half(normalize(image)).astype(np.float32)


def prep_label(label):
    return half(label.astype(np.float32)) >= 0.5


def make_input(views: dict, rows=slice(None)):
    """(8, H, W): 4 image channels (0 if not acquired) + 4 acquired flags."""
    ref = next(iter(views.values()))[rows]
    x = np.zeros((8, *ref.shape), np.float32)
    for i, v in enumerate(VIEWS):
        if v in views:
            x[i] = views[v][rows]
            x[4 + i] = 1.0
    return x


# -------------------------------------------------------------------- model ----


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin=8, widths=WIDTHS):
        super().__init__()
        self.down, c = nn.ModuleList(), cin
        for w in widths:
            self.down.append(block(c, w))
            c = w
        self.up, self.upb = nn.ModuleList(), nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.up.append(nn.ConvTranspose2d(c, w, 2, 2))
            self.upb.append(block(2 * w, w))
            c = w
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x, embed=False):
        skips = []
        for i, b in enumerate(self.down):
            x = b(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        z = x.mean(dim=(2, 3))
        for u, b in zip(self.up, self.upb):
            x = b(torch.cat([u(x), skips.pop()], 1))
        return (self.out(x), z) if embed else self.out(x)


def augment(x, rng):
    """Per-channel intensity augmentation of present image channels (numpy, in place).

    BSE channels (0, 1) are inverted together with p = 0.5, so the network cannot rely
    on "darkest = carbide". In v1 that rule labelled the dark etched boundaries of
    AsCast_Detail_Nital as carbide. (Checked afterwards: carbide is darker than the
    matrix in BSE in all 12 regions, so the sign itself never flips; the inversion is a
    strong augmentation, not a physical model.) SE contrast is kept.
    """
    invert_bse = rng.random() < 0.5
    for i in range(4):
        if x[4 + i, 0, 0] == 0:
            continue
        c = np.clip(x[i], 0, 1)
        if invert_bse and i < 2:
            c = 1 - c
        c = c ** rng.uniform(0.6, 1.6)
        c = (c - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.1, 0.1)
        if rng.random() < 0.3:
            from scipy.ndimage import gaussian_filter
            c = gaussian_filter(c, rng.uniform(0.3, 1.5))
        c = c + rng.normal(0, rng.uniform(0, 0.08), c.shape)
        x[i] = c
    return x


def train_unet(items, seed=0, iters=None, log=None):
    """items: list of (views dict of (H, W) arrays, label (H, W) bool, row slice)."""
    iters = iters or ITERS
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = UNet().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=iters, pct_start=0.1)
    others = [v for v in VIEWS if v != START]
    t0 = time.time()
    for it in range(iters):
        xb, yb = [], []
        for _ in range(BATCH):
            views, label, rows = items[rng.integers(len(items))]
            keep = {START} | {v for v in others if rng.random() < 0.5}
            x = make_input({v: views[v] for v in keep}, rows)
            y = label[rows].astype(np.float32)
            h, w = y.shape
            r0, c0 = rng.integers(0, h - CROP + 1), rng.integers(0, w - CROP + 1)
            x, y = x[:, r0:r0 + CROP, c0:c0 + CROP].copy(), y[r0:r0 + CROP, c0:c0 + CROP]
            k = rng.integers(4)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
            if rng.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
            xb.append(augment(np.ascontiguousarray(x), rng))
            yb.append(np.ascontiguousarray(y))
        x = torch.from_numpy(np.stack(xb)).to(DEV)
        y = torch.from_numpy(np.stack(yb))[:, None].to(DEV)
        logit = model(x)
        p = torch.sigmoid(logit)
        dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
        loss = F.binary_cross_entropy_with_logits(logit, y) + dice.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log and (it + 1) % 500 == 0:
            log(f"    iter {it+1}/{iters} loss {loss.item():.3f} ({time.time()-t0:.0f}s)")
    model.eval()
    return model


@torch.no_grad()
def predict(model, x):
    """x: (8, H, W). Returns mean prob map, per-TTA fractions, embedding."""
    xt = torch.from_numpy(x)[None].to(DEV)
    probs, fracs, emb = [], [], None
    for fy, fx in TTA:
        dims = [d for d, f in ((2, fy), (3, fx)) if f]
        xi = torch.flip(xt, dims) if dims else xt
        logit, z = model(xi, embed=True)
        p = torch.sigmoid(logit)
        p = torch.flip(p, dims) if dims else p
        p = p[0, 0].cpu().numpy()
        probs.append(p)
        fracs.append(float((p > 0.5).mean()))
        if emb is None:
            emb = z[0].cpu().numpy()
    return np.mean(probs, 0), np.array(fracs), emb


BN_ADAPT = ()  # v8 (V8_PLAN.md): prior weights for test-time BatchNorm adaptation; () = off
ALT_SOFT = False  # v10 (V10_PLAN.md): also record the soft fraction mean(p)


class bn_adapted:
    """v8: inside the block every BatchNorm2d normalises with
    (prior * running + image) / (prior + 1) mean and variance of its own input (prior 0 =
    the image's statistics; Schneider et al. 2020). Running statistics are restored on exit."""

    def __init__(self, model, prior):
        self.mods = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        self.prior = float(prior)

    def __enter__(self):
        self.saved = {id(m): (m.running_mean.clone(), m.running_var.clone()) for m in self.mods}
        self.hooks = [m.register_forward_pre_hook(self._pre) for m in self.mods]
        return self

    def _pre(self, m, inp):
        x = inp[0].float()
        rm, rv = self.saved[id(m)]
        k = self.prior
        m.running_mean.copy_((k * rm + x.mean((0, 2, 3))) / (k + 1))
        m.running_var.copy_((k * rv + x.var((0, 2, 3), unbiased=False)) / (k + 1))

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()
        for m in self.mods:
            rm, rv = self.saved[id(m)]
            m.running_mean.copy_(rm)
            m.running_var.copy_(rv)


# ------------------------------------------------------------ measurement ----


@dataclass
class Meas:
    views: tuple
    fraction: float
    mask: np.ndarray = field(repr=False)
    tta: float
    band: float
    spread: float
    nov: float
    alt: dict = field(default_factory=dict)  # v8: adapted fractions, {"fraction_bn<prior>": f}


@torch.no_grad()
def embed(model, x):
    return model(torch.from_numpy(x)[None].to(DEV), embed=True)[1][0].cpu().numpy()


class NoveltyRef:
    """Reference embeddings per view set; novelty in units of LOO NN distance."""

    def __init__(self, model, ref_inputs: dict):
        # ref_inputs: {view_set: [x (8, H, W), ...]}
        self.ref, self.scale = {}, {}
        for vs, xs in ref_inputs.items():
            e = np.stack([embed(model, x) for x in xs])
            mu, sd = e.mean(0), e.std(0) + 1e-6
            z = (e - mu) / sd
            d = np.linalg.norm(z[:, None] - z[None], axis=-1)
            np.fill_diagonal(d, np.inf)
            self.ref[vs] = (z, mu, sd)
            self.scale[vs] = float(np.median(d.min(1)))

    def __call__(self, vs, emb):
        z, mu, sd = self.ref[vs]
        return float(np.linalg.norm(z - (emb - mu) / sd, axis=1).min() / self.scale[vs])


class SetMeasurer:
    """Measures view sets of one region; caches each set's prediction (image-only)."""

    def __init__(self, model, novref, views: dict, rows=slice(None), alt=False):
        self.model, self.novref, self.views, self.rows = model, novref, views, rows
        self.cache = {}
        self.alt = alt and (bool(BN_ADAPT) or ALT_SOFT)  # v8 / v10: also record other readings

    def _pred(self, vs):
        if vs not in self.cache:
            x = make_input({v: self.views[v] for v in vs}, self.rows)
            p, fr, _ = predict(self.model, x)
            alts = {}
            if self.alt and ALT_SOFT:
                alts["fraction_soft"] = float(p.mean())
            if self.alt:
                for k in BN_ADAPT:
                    with bn_adapted(self.model, k):
                        alts[f"fraction_bn{k:g}"] = float((predict(self.model, x)[0] > 0.5).mean())
            self.cache[vs] = (p, fr, embed(self.model, x), alts)
        return self.cache[vs]

    def __call__(self, vs) -> Meas:
        vs = canon(vs)
        assert all(v in self.views for v in vs)
        p, fr, emb, alts = self._pred(vs)
        mask = p > 0.5
        subs = [canon(c) for k in range(len(vs)) for c in itertools.combinations(vs, k + 1)
                if START in c]
        fracs = [float((self._pred(s)[0] > 0.5).mean()) for s in subs]
        spread = float(np.ptp(fracs)) if len(fracs) > 1 else 0.0
        return Meas(vs, float(mask.mean()), mask, float(fr.std()),
                    float(((p > 0.2) & (p < 0.8)).mean()), spread, self.novref(vs, emb), alts)


def unc(m):
    return m.tta + m.band + m.spread


# ------------------------------------------------------------- calibration ----


@dataclass
class Cal:
    b: np.ndarray
    q: float
    order: list
    rows: list = field(repr=False)

    def bound_pp(self, m):
        return 100 * self.q * raw(self.b, m.nov, unc(m))


def raw(b, nov, u):
    return max(0.01, b[0] + b[1] * nov + b[2] * u)


def all_sets_inputs(views_by_roi, rows=slice(None)):
    return {vs: [make_input({v: vw[v] for v in vs}, rows) for vw in views_by_roi]
            for vs in view_sets()}


def calibrate(train_regions, V, L, log):
    """V/L: {roi: views dict / label} at half resolution (training ROIs only)."""
    rows = []
    specs = sorted({r["specimen"] for r in train_regions})
    # (i) cross-specimen: train on one training specimen, predict the other.
    for held in specs:
        fit = [r["roi"] for r in train_regions if r["specimen"] != held]
        val = [r for r in train_regions if r["specimen"] == held]
        log(f"  calib cross-specimen: train {fit[0].split('_')[0]}.. -> {held}")
        model = train_unet([(V[r], L[r], slice(None)) for r in fit], seed=1)
        nref = NoveltyRef(model, all_sets_inputs([V[r] for r in fit]))
        for r in val:
            truth = float(L[r["roi"]].mean())
            sm = SetMeasurer(model, nref, V[r["roi"]])
            for vs in view_sets():
                m = sm(vs)
                rows.append(dict(kind="cross_specimen", roi=r["roi"], views=vs,
                                 err=abs(m.fraction - truth), nov=m.nov, tta=m.tta,
                                 band=m.band, spread=m.spread))
    # (ii) same-specimen spatial hold-out: top halves -> bottom halves.
    log("  calib spatial hold-out: top halves -> bottom halves")
    rois = [r["roi"] for r in train_regions]
    h = L[rois[0]].shape[0]
    top, bot = slice(0, h // 2), slice(h // 2, h)
    model = train_unet([(V[r], L[r], top) for r in rois], seed=2)
    nref = NoveltyRef(model, all_sets_inputs([V[r] for r in rois], top))
    for r in rois:
        truth = float(L[r][bot].mean())
        sm = SetMeasurer(model, nref, V[r], bot)
        for vs in view_sets():
            m = sm(vs)
            rows.append(dict(kind="spatial_holdout", roi=r, views=vs,
                             err=abs(m.fraction - truth), nov=m.nov, tta=m.tta,
                             band=m.band, spread=m.spread))
    A = np.array([[1.0, x["nov"], x["tta"] + x["band"] + x["spread"]] for x in rows])
    e = np.array([x["err"] for x in rows])
    b, _ = nnls(A, e)
    ratios = np.sort([x["err"] / raw(b, x["nov"], x["tta"] + x["band"] + x["spread"])
                      for x in rows])
    k = min(len(ratios), int(np.ceil(CONFORMAL_LEVEL * (len(ratios) + 1))))
    q = float(ratios[k - 1])
    # Acquisition order from cross-specimen rows (the regime that matters at test).
    cs = [x for x in rows if x["kind"] == "cross_specimen"]
    err = {(x["roi"], x["views"]): x["err"] for x in cs}
    by = {r["roi"]: r for r in train_regions}
    cr = sorted({x["roi"] for x in cs})
    current, order, remaining = (START,), [], [v for v in VIEWS if v != START]
    while remaining:
        def gain(v):
            nxt = canon((*current, v))
            return (np.mean([err[(r, current)] - err[(r, nxt)] for r in cr])
                    / np.mean([cost_of(by[r], v) for r in cr]))
        best = max(remaining, key=gain)
        order.append(best)
        remaining.remove(best)
        current = canon((*current, best))
    return Cal(b, q, order, rows)


# ------------------------------------------------------------------ policy ----


def run_policy(region, loader, model, novref, cal, tolerance_pp=5.0):
    """Sequential stop rule through the starter's label-free Replay."""
    replay = Replay(region, loader)
    views, trace = {START: prep_view(replay.request(START).image)}, []
    sm = SetMeasurer(model, novref, views)  # sees only views acquired so far
    while True:
        m = sm(canon(views))
        bound = cal.bound_pp(m)
        trace.append(dict(views="+".join(m.views), fraction=m.fraction, bound_pp=bound,
                          nov=m.nov, cost=replay.cost))
        if bound <= tolerance_pp:
            return m, bound, True, replay, trace
        nxt = next((v for v in cal.order if v not in views), None)
        if nxt is None:
            return m, bound, False, replay, trace
        views[nxt] = prep_view(replay.request(nxt).image)
