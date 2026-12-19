"""Bigger U-Net GPU experiment for Microscopy Hackathon 3 challenge 3.19.

Exploratory follow-up, requested by Ali after the small CPU U-Net lost to
the classical v2 estimator (SE-low 3-class multi-Otsu, darkest class;
7.54 pp MAE accept-all at imaging cost 0.84 us*Mpx, 6/12 regions within
5 pp). Small model reference: base width 12, ~275k params, 256x256
patches, 20 epochs x 16 steps x batch 4 (1,280 patches/fold-seed),
seed-mean 9.33 pp, 2-seed ensemble 8.86 pp, LOSO calibrated acceptance
0/12.

This experiment (predeclared before any GPU run):
- Bigger U-Net: base width 32, ~1.95M params (about 7x the small model).
- Input: cheap low-dwell views only, SE-low + BSE-low (2 channels),
  matching the classical v2 imaging cost of 0.84 us*Mpx.
- 512x512 patches, batch 4, 40 epochs x 24 steps (3,840 patches per
  fold-seed, 3x the small model's patch count), AdamW + cosine LR with
  3-epoch linear warmup, focal (gamma=2) + soft Dice loss, mixed
  precision on GPU.
- Augmentation: flips/rot90, small affine + smooth elastic displacement,
  common + per-channel gamma/contrast/brightness jitter, Gaussian noise,
  occasional blur. All augmentation parameters are fixed here, in advance.
- Leave-one-specimen-out: 3 folds x 2 seeds. Held-out specimen never
  influences training, normalisation beyond per-image p1/p99 (same as the
  classical pipeline), or model selection (fixed epoch count; no early
  stopping on held-out data).
- Inference: overlap-averaged tiling (512 tile, 384 stride) with flip
  test-time augmentation (identity, h-flip, v-flip, both).
- PRIMARY endpoint (predeclared): 2-seed ensemble soft fraction
  (mean predicted probability over the full 1024x1024 region, probability
  maps averaged across seeds) MAE in percentage points across the
  12 regions, compared with classical v2 at 7.54 pp. Secondary:
  per-seed soft MAE, hard (0.5) fraction MAE, per-specimen MAE,
  within-5pp count, IoU/Dice, uncertainty ranking + LOSO calibrated
  acceptance at 5 pp tolerance.

Honesty notes: this is an exploratory follow-up designed after seeing the
small-model and classical results on the same 12 regions, so even a win
here carries selection bias and is not clean held-out evidence for the
*choice* of method. Within the experiment, the LOSO protocol itself has
no leakage: no threshold, epoch count or seed is chosen using held-out
data. Report per-specimen numbers whatever they are.

No pretrained encoder: deliberately, to avoid fragile weight downloads
in Colab and unknown provenance for SEM domain shift. The model is
trained from scratch on the 2 training specimens of each fold.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

CLASSICAL_MAE_PP = 7.54
CLASSICAL_PER_SPECIMEN_PP = {
    "AsCast": 8.02, "Q980_0h_WC": 4.12, "Q980_9h_AC": 10.47}
SMALL_UNET_SEED_MEAN_PP = 9.33
SMALL_UNET_ENSEMBLE_PP = 8.86


@dataclass
class Config:
    """Predeclared training/evaluation configuration.

    The notebook passes explicit values; the smoke test overrides a few
    fields (base/patch/batch/epochs/steps/seeds/folds) to run tiny on CPU.
    Changing these after seeing GPU results would break the predeclared
    protocol -- if you change them, label the run exploratory.
    """
    channels: tuple = ("se_low", "bse_low")
    base: int = 32
    patch: int = 512
    batch: int = 4
    epochs: int = 40
    steps_per_epoch: int = 24
    seeds: tuple = (0, 1)
    lr: float = 8e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    focal_gamma: float = 2.0
    tile: int = 512
    stride: int = 384
    tta: bool = True
    require_gpu: bool = True
    # None = all specimens as held-out folds; smoke test sets one specimen.
    folds: tuple | None = None
    label: str = "ai_gpu"

    def patches_per_fold_seed(self) -> int:
        return self.epochs * self.steps_per_epoch * self.batch


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_regions(root, channels=("se_low", "bse_low")):
    """Load processed starter layout; per-image p1/p99 normalisation."""
    root = Path(root)
    idx = json.loads((root / "index.json").read_text())
    regions = []
    for entry in idx["regions"]:
        roi, specimen = entry["roi"], entry["specimen"]
        imgs = []
        for view in channels:
            a = np.load(root / "images" / f"{roi}__{view}.npy").astype(np.float32)
            lo, hi = np.percentile(a, [1, 99])
            imgs.append(np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
                        .astype(np.float32))
        label = np.load(root / "labels" / f"{roi}.npy").astype(np.float32)
        regions.append({
            "region": roi, "specimen": specimen,
            "x": np.stack(imgs), "y": label,
            "true_fraction": float(label.mean()),
        })
    return regions


# --------------------------------------------------------------------------
# Model: bigger U-Net (base 32, ~1.95M params at in_ch=2)
# --------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        groups = 8 if cout % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(groups, cout), nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(groups, cout), nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class BiggerUNet(nn.Module):
    """Same topology as the small experiment's U-Net, base width 32
    (32/64/128 encoder, 256 bottleneck) instead of 12."""

    def __init__(self, in_ch, base=32):
        super().__init__()
        self.enc1 = Block(in_ch, base)
        self.enc2 = Block(base, base * 2)
        self.enc3 = Block(base * 2, base * 4)
        self.bot = Block(base * 4, base * 8)
        self.dec3 = Block(base * 8 + base * 4, base * 4)
        self.dec2 = Block(base * 4 + base * 2, base * 2)
        self.dec1 = Block(base * 2 + base, base)
        self.head = nn.Conv2d(base, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bot(self.pool(e3))
        d3 = self.dec3(torch.cat([F.interpolate(
            b, scale_factor=2, mode="bilinear", align_corners=False), e3], 1))
        d2 = self.dec2(torch.cat([F.interpolate(
            d3, scale_factor=2, mode="bilinear", align_corners=False), e2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(
            d2, scale_factor=2, mode="bilinear", align_corners=False), e1], 1))
        return self.head(d1)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------
# Augmentation
# --------------------------------------------------------------------------

def _elastic_affine(x, y, gen):
    """Small affine (rot +-15deg, scale 0.9-1.1, shift +-5%) plus a smooth
    elastic displacement field, applied identically to x and y."""
    B, _, H, W = x.shape
    angle = float(torch.empty(()).uniform_(-0.26, 0.26, generator=gen))
    scale = float(torch.empty(()).uniform_(0.9, 1.1, generator=gen))
    tx = float(torch.empty(()).uniform_(-0.05, 0.05, generator=gen))
    ty = float(torch.empty(()).uniform_(-0.05, 0.05, generator=gen))
    cos, sin = math.cos(angle) / scale, math.sin(angle) / scale
    theta = torch.tensor([[cos, -sin, tx], [sin, cos, ty]],
                         dtype=torch.float32).unsqueeze(0).repeat(B, 1, 1)
    grid = F.affine_grid(theta, size=(B, 1, H, W), align_corners=False)
    # smooth elastic field: low-res random displacement, upsampled
    if torch.rand((), generator=gen) < 0.7:
        amp = float(torch.empty(()).uniform_(0.0, 0.02, generator=gen))
        coarse = torch.randn(B, H // 64 + 2, W // 64 + 2, 2,
                             generator=gen) * amp
        disp = F.interpolate(coarse.permute(0, 3, 1, 2), size=(H, W),
                             mode="bilinear",
                             align_corners=False).permute(0, 2, 3, 1)
        grid = grid + disp
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection",
                      align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="reflection",
                      align_corners=False)
    return x, y


def augment(x, y, gen):
    """x: BxCxHxW in [0,1], y: Bx1xHxW. Geometric + intensity augmentation."""
    if torch.rand((), generator=gen) < 0.5:
        x, y = torch.flip(x, [-1]), torch.flip(y, [-1])
    if torch.rand((), generator=gen) < 0.5:
        x, y = torch.flip(x, [-2]), torch.flip(y, [-2])
    k = int(torch.randint(0, 4, (), generator=gen))
    if k:
        x, y = torch.rot90(x, k, [-2, -1]), torch.rot90(y, k, [-2, -1])
    x, y = _elastic_affine(x.contiguous(), y.contiguous(), gen)
    # common gamma/contrast/brightness (all channels together)
    gamma = float(torch.empty(()).uniform_(0.5, 2.0, generator=gen))
    contrast = float(torch.empty(()).uniform_(0.6, 1.5, generator=gen))
    bright = float(torch.empty(()).uniform_(-0.12, 0.12, generator=gen))
    x = x.clamp(1e-4, 1) ** gamma
    x = (x - 0.5) * contrast + 0.5 + bright
    # per-channel jitter (detector balance shifts between specimens)
    B, C = x.shape[:2]
    cj = torch.empty(B, C, 1, 1).uniform_(0.8, 1.25, generator=gen)
    bj = torch.empty(B, C, 1, 1).uniform_(-0.06, 0.06, generator=gen)
    x = x * cj + bj
    # occasional blur (dwell/focus variation)
    if torch.rand((), generator=gen) < 0.25:
        kernel = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]])
        kernel = (kernel / kernel.sum()).view(1, 1, 3, 3).repeat(C, 1, 1, 1)
        x = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernel,
                     groups=C)
    # noise (low-dwell views are noisy)
    if torch.rand((), generator=gen) < 0.8:
        sigma = float(torch.empty(()).uniform_(0.0, 0.08, generator=gen))
        x = x + torch.randn(x.shape, generator=gen) * sigma
    return x.clamp(0, 1).float().contiguous(), y.float().contiguous()


# --------------------------------------------------------------------------
# Training / inference
# --------------------------------------------------------------------------

def train_fold(train_regions, cfg: Config, seed, device):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = BiggerUNet(len(cfg.channels), base=cfg.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * cfg.steps_per_epoch
    warmup_steps = cfg.warmup_epochs * cfg.steps_per_epoch

    def lr_at(step):
        if step < warmup_steps:
            return cfg.lr * (step + 1) / max(warmup_steps, 1)
        t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * t))

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    xs = [torch.from_numpy(r["x"]) for r in train_regions]
    ys = [torch.from_numpy(r["y"][None]) for r in train_regions]
    H = xs[0].shape[-1]
    patch = min(cfg.patch, H)
    history, step = [], 0
    for epoch in range(cfg.epochs):
        model.train()
        tot, dice_tot = 0.0, 0.0
        for _ in range(cfg.steps_per_epoch):
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            xb, yb = [], []
            for _ in range(cfg.batch):
                i = int(rng.integers(len(xs)))
                top = int(rng.integers(0, H - patch + 1))
                left = int(rng.integers(0, H - patch + 1))
                xb.append(xs[i][:, top:top + patch, left:left + patch])
                yb.append(ys[i][:, top:top + patch, left:left + patch])
            x, y = augment(torch.stack(xb), torch.stack(yb), gen)
            x, y = x.to(device, non_blocking=True), y.to(device,
                                                         non_blocking=True)
            with torch.autocast("cuda", enabled=use_amp):
                logits = model(x)
                # focal loss (gamma=2) + soft Dice
                bce = F.binary_cross_entropy_with_logits(
                    logits, y, reduction="none")
                p_t = torch.exp(-bce)
                focal = ((1 - p_t) ** cfg.focal_gamma * bce).mean()
                p = torch.sigmoid(logits.float())
                inter = (p * y).sum(dim=(1, 2, 3))
                dice_loss = 1 - ((2 * inter + 1) /
                                 (p.sum(dim=(1, 2, 3)) +
                                  y.sum(dim=(1, 2, 3)) + 1)).mean()
                loss = focal + dice_loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            tot += float(loss.detach())
            dice_tot += float(1 - dice_loss.detach())
        history.append({"epoch": epoch,
                        "train_loss": tot / cfg.steps_per_epoch,
                        "train_patch_dice": dice_tot / cfg.steps_per_epoch})
        if epoch % 5 == 0 or epoch == cfg.epochs - 1:
            print(f"    epoch {epoch:3d}/{cfg.epochs} "
                  f"loss {history[-1]['train_loss']:.4f} "
                  f"train-patch Dice {history[-1]['train_patch_dice']:.3f}",
                  flush=True)
    return model, history


@torch.no_grad()
def _predict_tiled(model, x_np, device, tile, stride):
    model.eval()
    C, H, W = x_np.shape
    tile = min(tile, H, W)
    prob = np.zeros((H, W), dtype=np.float64)
    weight = np.zeros((H, W), dtype=np.float64)
    wy = np.hanning(tile + 2)[1:-1]
    wx = np.hanning(tile + 2)[1:-1]
    w2 = np.outer(wy, wx) + 1e-3
    starts_y = sorted(set(list(range(0, H - tile + 1, stride)) + [H - tile]))
    starts_x = sorted(set(list(range(0, W - tile + 1, stride)) + [W - tile]))
    use_amp = device == "cuda"
    for top in starts_y:
        for left in starts_x:
            tile_x = torch.from_numpy(
                x_np[:, top:top + tile, left:left + tile][None]).to(device)
            with torch.autocast("cuda", enabled=use_amp):
                logits = model(tile_x)
            p = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
            prob[top:top + tile, left:left + tile] += p * w2
            weight[top:top + tile, left:left + tile] += w2
    return prob / weight


@torch.no_grad()
def predict_region(model, x_np, device, cfg: Config):
    """Overlap-averaged probability map, flip TTA if cfg.tta."""
    if not cfg.tta:
        return _predict_tiled(model, x_np, device, cfg.tile, cfg.stride)
    probs = []
    for flip_axes in [(), (-1,), (-2,), (-2, -1)]:
        xf = np.flip(x_np, axis=flip_axes) if flip_axes else x_np
        p = _predict_tiled(model, np.ascontiguousarray(xf), device,
                           cfg.tile, cfg.stride)
        if flip_axes:
            p = np.flip(p, axis=tuple(a + 2 for a in flip_axes))
        probs.append(np.ascontiguousarray(p))
    return np.mean(probs, axis=0)


# --------------------------------------------------------------------------
# Uncertainty / calibrated acceptance
# --------------------------------------------------------------------------

def spearman(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def loso_calibrated_acceptance(df, score_col, tolerance=0.05,
                               error_col="ai_error_pp"):
    """2-bin (median split) expected-error calibration, fitted per fold on
    the other specimens' out-of-fold errors only. Accept if calibrated
    expected error <= tolerance. No threshold tuned on held-out data."""
    rows = []
    for spec, held in df.groupby("specimen"):
        train = df[df.specimen != spec]
        edge = train[score_col].median()
        lo = train.loc[train[score_col] <= edge, error_col]
        hi = train.loc[train[score_col] > edge, error_col]
        lo_err = (lo.mean() if len(lo) else train[error_col].mean()) / 100
        hi_err = (hi.mean() if len(hi) else train[error_col].mean()) / 100
        for _, r in held.iterrows():
            exp_err = lo_err if r[score_col] <= edge else hi_err
            rows.append({"region": r.region, "specimen": spec,
                         "score": r[score_col],
                         "expected_error": exp_err,
                         "accepted": bool(exp_err <= tolerance),
                         "true_error_pp": r[error_col]})
    out = pd.DataFrame(rows)
    acc = out[out.accepted]
    return {
        "score": score_col,
        "coverage": len(acc) / len(out) if len(out) else float("nan"),
        "mae_pp_accepted": (float(acc.true_error_pp.mean())
                            if len(acc) else float("nan")),
        "wrong_stop_rate": (float((acc.true_error_pp > tolerance * 100)
                                  .mean()) if len(acc) else float("nan")),
        "n_accepted": int(len(acc)), "n_regions": int(len(out)),
        "detail": out,
    }


# --------------------------------------------------------------------------
# Full experiment
# --------------------------------------------------------------------------

def _region_metrics(p, y):
    soft = float(p.mean())
    hard_mask = p >= 0.5
    hard = float(hard_mask.mean())
    yb = y > 0.5
    inter = float((hard_mask & yb).sum())
    union = float((hard_mask | yb).sum())
    eps = 1e-7
    entropy = float((-(p * np.log(p + eps) +
                       (1 - p) * np.log(1 - p + eps))).mean())
    return {
        "soft_fraction": soft, "hard_fraction": hard,
        "iou": inter / union if union else float("nan"),
        "dice": float(2 * inter / max(hard_mask.sum() + yb.sum(), 1)),
        "entropy": entropy,
        "ambiguous_mass": float(((p >= 0.3) & (p <= 0.7)).mean()),
    }


def run_experiment(regions, classical_rows, cfg: Config, device):
    """LOSO bigger-U-Net experiment.

    regions: list from load_regions. classical_rows: dict region -> dict
    with se_low_multiotsu / se_error_pp / disagreement (may be {}).
    Returns (per_seed_df, ensemble_df, summary_dict).
    """
    specimens = sorted({r["specimen"] for r in regions})
    folds = list(cfg.folds) if cfg.folds else specimens
    print(f"Config: {asdict(cfg)}")
    print(f"Device: {device} | regions: {len(regions)} | "
          f"specimens: {specimens} | folds: {folds}")
    probe = BiggerUNet(len(cfg.channels), base=cfg.base)
    print(f"Model: BiggerUNet base={cfg.base}, "
          f"{count_params(probe):,} params "
          f"(small CPU model was base=12, ~275k)")
    del probe

    rows, prob_store = [], {}
    t_start = time.time()
    for held in folds:
        train_r = [r for r in regions if r["specimen"] != held]
        test_r = [r for r in regions if r["specimen"] == held]
        for seed in cfg.seeds:
            print(f"\nFold held-out={held} seed={seed} "
                  f"(train {len(train_r)} regions, "
                  f"{cfg.patches_per_fold_seed():,} patches)", flush=True)
            t0 = time.time()
            model, hist = train_fold(train_r, cfg, seed, device)
            train_s = time.time() - t0
            for r in test_r:
                p = predict_region(model, r["x"], device, cfg)
                prob_store[(r["region"], seed)] = p.astype(np.float32)
                m = _region_metrics(p, r["y"])
                crow = classical_rows.get(r["region"], {})
                row = {
                    "specimen": held, "region": r["region"], "seed": seed,
                    "true_fraction": r["true_fraction"],
                    "ai_soft_fraction": m["soft_fraction"],
                    "ai_hard_fraction": m["hard_fraction"],
                    "ai_error_pp": abs(m["soft_fraction"] -
                                       r["true_fraction"]) * 100,
                    "ai_hard_error_pp": abs(m["hard_fraction"] -
                                            r["true_fraction"]) * 100,
                    "iou": m["iou"], "dice": m["dice"],
                    "entropy": m["entropy"],
                    "ambiguous_mass": m["ambiguous_mass"],
                    "classical_se_fraction": crow.get("se_low_multiotsu",
                                                      np.nan),
                    "classical_error_pp": crow.get("se_error_pp", np.nan),
                    "classical_disagreement": crow.get("disagreement",
                                                       np.nan),
                    "train_seconds": round(train_s, 1),
                    "final_train_dice": hist[-1]["train_patch_dice"],
                }
                rows.append(row)
                print(f"  {r['region']}: true {r['true_fraction']:.3f} "
                      f"AI soft {m['soft_fraction']:.3f} "
                      f"(err {row['ai_error_pp']:.2f}pp) "
                      f"classical err {row['classical_error_pp']:.2f}pp "
                      f"IoU {m['iou']:.3f}", flush=True)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    total_s = time.time() - t_start
    df = pd.DataFrame(rows)

    # ---- Ensemble: average probability maps across seeds per region ----
    ens_rows = []
    for r in regions:
        if r["specimen"] not in folds:
            continue
        probs = [prob_store[(r["region"], s)] for s in cfg.seeds
                 if (r["region"], s) in prob_store]
        if not probs:
            continue
        p_ens = np.mean(probs, axis=0)
        m = _region_metrics(p_ens, r["y"])
        crow = classical_rows.get(r["region"], {})
        seed_fracs = [float(p.mean()) for p in probs]
        ens_rows.append({
            "specimen": r["specimen"], "region": r["region"],
            "true_fraction": r["true_fraction"],
            "ai_soft_fraction": m["soft_fraction"],
            "ai_hard_fraction": m["hard_fraction"],
            "ai_error_pp": abs(m["soft_fraction"] -
                               r["true_fraction"]) * 100,
            "ai_hard_error_pp": abs(m["hard_fraction"] -
                                    r["true_fraction"]) * 100,
            "seed_fraction_sd_pp": float(np.std(seed_fracs) * 100),
            "seed_prob_std": float(np.mean(np.std(probs, axis=0))),
            "iou": m["iou"], "dice": m["dice"],
            "entropy": m["entropy"], "ambiguous_mass": m["ambiguous_mass"],
            "classical_se_fraction": crow.get("se_low_multiotsu", np.nan),
            "classical_error_pp": crow.get("se_error_pp", np.nan),
            "classical_disagreement": crow.get("disagreement", np.nan),
        })
    ens = pd.DataFrame(ens_rows)
    ens["ai_minus_classical_frac"] = (ens.ai_soft_fraction -
                                      ens.classical_se_fraction).abs()

    summary = summarise(df, ens, cfg, total_s)
    return df, ens, summary


def summarise(df, ens, cfg: Config, total_s):
    """Print + return the honest comparison vs classical v2 (7.54 pp)."""
    print(f"\n{'=' * 72}")
    print(f"BIGGER U-NET GPU EXPERIMENT ({cfg.label}) -- total {total_s:.0f}s")
    print(f"{'=' * 72}")
    per_seed = {}
    for seed, sdf in df.groupby("seed"):
        per_seed[int(seed)] = {
            "mae_pp": float(sdf.ai_error_pp.mean()),
            "macro_mae_pp": float(sdf.groupby("specimen")
                                  .ai_error_pp.mean().mean()),
            "within_5pp": int((sdf.ai_error_pp <= 5).sum()),
            "per_specimen_pp": {k: float(v) for k, v in
                                sdf.groupby("specimen")
                                .ai_error_pp.mean().items()},
        }
        print(f"Seed {seed}: AI soft MAE {per_seed[int(seed)]['mae_pp']:.2f}pp "
              f"within5 {per_seed[int(seed)]['within_5pp']}/{len(sdf)}")
    ens_mae = float(ens.ai_error_pp.mean())
    ens_macro = float(ens.groupby("specimen").ai_error_pp.mean().mean())
    ens_within = int((ens.ai_error_pp <= 5).sum())
    worst = ens.loc[ens.ai_error_pp.idxmax()]
    print(f"\nPRIMARY (predeclared): 2-seed ensemble soft MAE "
          f"{ens_mae:.2f}pp (specimen-macro {ens_macro:.2f}pp), "
          f"within5 {ens_within}/{len(ens)}, "
          f"worst {worst.ai_error_pp:.2f}pp ({worst.region})")
    print(f"Classical v2 reference: {CLASSICAL_MAE_PP:.2f}pp, "
          f"within5 6/12 | small U-Net seed-mean "
          f"{SMALL_UNET_SEED_MEAN_PP:.2f}pp, ensemble "
          f"{SMALL_UNET_ENSEMBLE_PP:.2f}pp")
    table = ens.groupby("specimen")[["ai_error_pp", "classical_error_pp"]] \
        .mean().round(2)
    table.columns = ["AI ensemble MAE pp", "Classical v2 MAE pp"]
    print("\nPer-specimen MAE:")
    print(table.to_string())
    beat = ens_mae < CLASSICAL_MAE_PP
    print(f"\nVERDICT: bigger U-Net ensemble "
          f"{'BEAT' if beat else 'did NOT beat'} classical v2 "
          f"({ens_mae:.2f}pp vs {CLASSICAL_MAE_PP:.2f}pp).")
    print("Reminder: exploratory follow-up on the same 12 regions; "
          "a win would still carry selection bias for the method choice.")

    print("\nUncertainty Spearman vs ensemble fraction error:")
    unc = {}
    for col in ["entropy", "ambiguous_mass", "seed_prob_std",
                "seed_fraction_sd_pp", "ai_minus_classical_frac",
                "classical_disagreement"]:
        rho = spearman(ens[col], ens.ai_error_pp)
        unc[col] = rho
        print(f"  {col}: {rho:.2f}")
    print("\nLOSO calibrated acceptance @5pp (calibration fitted on other "
          "specimens' out-of-fold errors only):")
    cal = {}
    for col in ["entropy", "ambiguous_mass", "seed_prob_std",
                "ai_minus_classical_frac"]:
        res = loso_calibrated_acceptance(ens, col)
        cal[col] = {k: v for k, v in res.items() if k != "detail"}
        print(f"  {col}: coverage {res['coverage']:.2f} "
              f"({res['n_accepted']}/{res['n_regions']}), accepted MAE "
              f"{res['mae_pp_accepted']:.2f}pp, wrong-stop "
              f"{res['wrong_stop_rate']}")
    print("Classical reference: policy v2 calibrated coverage 0.08 "
          "(1/12), accepted MAE 3.19pp, wrong-stop 0.00; exploratory "
          "gate coverage 0.33, MAE 3.72pp macro.")

    return {
        "label": cfg.label,
        "config": asdict(cfg),
        "total_seconds": round(total_s, 1),
        "primary_ensemble_mae_pp": ens_mae,
        "ensemble_macro_mae_pp": ens_macro,
        "ensemble_within_5pp": ens_within,
        "ensemble_hard_mae_pp": float(ens.ai_hard_error_pp.mean()),
        "per_seed": per_seed,
        "per_specimen_ensemble_pp": {k: float(v) for k, v in
                                     ens.groupby("specimen")
                                     .ai_error_pp.mean().items()},
        "classical_mae_pp": CLASSICAL_MAE_PP,
        "beat_classical": bool(beat),
        "uncertainty_spearman": unc,
        "loso_calibrated_acceptance": cal,
        "mean_iou": float(ens.iou.mean()),
        "mean_dice": float(ens.dice.mean()),
    }
