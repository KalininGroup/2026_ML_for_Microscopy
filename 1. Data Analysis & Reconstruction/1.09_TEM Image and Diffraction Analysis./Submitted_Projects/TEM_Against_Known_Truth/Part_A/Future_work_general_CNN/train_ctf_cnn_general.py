"""Train ONE CNN that estimates defocus and two-fold astigmatism for ANY (uncorrected) microscope: any accelerating
voltage (60–300 kV), Cs (0.5–3 mm), pixel size (0.5–1.8 Å), focal spread, illumination convergence, under- and
overfocus, dose 5–5000 e⁻/px, and several specimens. Images are generated on the GPU as it trains
(gpu_ctf_images_general.py); none are stored.

What is different from train_ctf_cnn.py (the challenge-only model):

 1. Universal coordinates. The rings depend on the microscope only through k_unit = (Cs λ³)^¼ and df_unit = √(Cs λ)
    (see gpu_ctf_images_general.py). The power spectrum is resampled onto a fixed grid of k* = k · k_unit, and the
    network predicts Δf* = Δf / df_unit and A1* = A1 / df_unit. So the network never has to learn the microscope:
    at inference you give it the image plus kV, Cs and pixel size (all known on any microscope), and multiply its
    answer by df_unit to get nm. Input channels: the spectrum, a mask of the valid region (it depends on pixel size
    and the Nyquist limit), and the kx*, ky* position.
 2. Validation that the model has not just learned the training specimens: the "general" validation set uses random
    microscopes on specimen areas held out of training. A "challenge" validation set (the hackathon microscope and
    area) is reported alongside. Scores use the challenge's formula after converting to the 200 kV / 1.2 mm
    microscope (so 5 nm defocus tolerance there = the same fraction of a ring at any microscope).
 3. Optuna tuning (`tune`) and early stopping (`train`).

Commands
    python train_ctf_cnn_general.py train --steps 300 --val-every 100 --run-name try      # quick check
    python train_ctf_cnn_general.py tune  --study-name ctf_general --n-trials 20 --max-hours 11.5
    python train_ctf_cnn_general.py train --from-study ctf_general --run-name general_r18 --max-hours 23.5
    python train_ctf_cnn_general.py train --run-name general_r18 --resume                 # continue a stopped job
    python train_ctf_cnn_general.py test  --run-name general_r18                          # score a saved model again

Testing (all on the HPC, at the end of every `train` and by `test`):
    - a 1000-image GENERAL TEST SET from specimen areas that neither training nor validation ever use. It is built
      once from a fixed seed (at the start of the first `train`), saved to <out>/general_test_set/ (images.npz,
      cases.csv, TRUTH.csv; about 150 MB) and loaded by every later run, so all models are scored on the same images:
          200  the challenge microscope (200 kV, Cs 1.2 mm, 0.893 Å, −150 to −20 nm, 0–40 nm) on new specimen areas
          600  random microscopes, 150 in each defocus regime: underfocus as in the challenge, deep underfocus
               (to about −300 nm at 200 kV), near focus (−20 to 0 nm equivalent) and overfocus
          100  a pixel size never trained on (1.56 Å)
          100  a specimen never trained on (MAPbBr₃ nanocubes on carbon)
      Doses 10 / 50 / 200 / 1000 e⁻/px and noise-free; half with a camera blur. The report breaks the score down by
      each of these and by kV, Cs, pixel size, astigmatism and specimen, and runs the challenge-only CNN
      (models/resnet18_full.pt, if present) on the same images for comparison.
    - the repo's 200-image challenge test set, if the ctf_test_set folder is copied next to the HPC folder.

Tuning in parallel: start the same `tune` command in several jobs (e.g. a SLURM array, one GPU each). They share one
study through a journal file in --out (safe on shared file systems) and each runs its own trials. Each trial trains
for --trial-images images with a fixed-length schedule; poor trials are stopped early by the pruner. Then run `train
--from-study` once: it reads the best trial's settings and trains until the validation score stops improving.

Example SLURM array for tuning (names of partitions/modules differ between clusters):
    #!/bin/bash
    #SBATCH --job-name=ctf-tune
    #SBATCH --array=0-3
    #SBATCH --gres=gpu:1
    #SBATCH --cpus-per-task=8
    #SBATCH --mem=32G
    #SBATCH --time=12:00:00
    module load <your cluster's Python / CUDA module>
    python train_ctf_cnn_general.py tune --study-name ctf_general --n-trials 50 --max-hours 11.5

Files needed in one folder: this script, gpu_ctf_images_general.py, specimen_maps_general.npz (18 MB). Optional, for
the comparisons: train_ctf_cnn.py + gpu_ctf_images.py + models/resnet18_full.pt, and ../ctf_test_set. In the
repository (Part_A/Future_work_general_CNN/) these are found automatically in ../HPC and ../ctf_test_set.
Python with numpy, PyTorch, and optuna (pip install optuna) for `tune` / `--from-study`.

Outputs, in --out (default ./models):
    <run>.pt, <run>_last.pt, <run>_history.csv     best model, resumable state, one row per validation check
    <run>_general_test_report.csv                  the general test, broken down (also printed in the job log)
    <run>_general_test_predictions.csv             its 1000 predictions
    <run>_test_predictions.csv                     the 200 challenge-style test images, if --test-set is found
    general_test_set/                              the general test set itself (images + truth), reusable by anything
    <study>.journal, <study>_trials.csv            the Optuna study and a table of its trials
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
HPC = os.path.join(os.path.dirname(HERE), "HPC")   # in the repo the challenge model's code is in Part_A/HPC
if HPC not in sys.path:
    sys.path.append(HPC)
OLD_MODEL = next((p for p in (os.path.join(HERE, "models", "resnet18_full.pt"), os.path.join(HPC, "models", "resnet18_full.pt"))
                  if os.path.exists(p)), os.path.join(HERE, "models", "resnet18_full.pt"))
from gpu_ctf_images_general import GeneralCTFGenerator, Ranges, DEFAULT_MAPS, CROP, units  # noqa: E402

DF_UNIT_200 = float(units(200.0, 1.2)[0])           # 54.9 nm: converts universal units to the challenge microscope
TOL_STAR = np.array([5.0, 3.0, 3.0]) / DF_UNIT_200  # the challenge tolerances (5, 3, 3 nm) in universal units
# targets are Δf*, A1*·cos2θ, A1*·sin2θ; the network works with numbers of order 1
OFFSET, SCALE = (-2.0, 0.0, 0.0), (2.5, 0.8, 0.8)
GEN_DOSES = ("20", "50", "200", "1000", "noise-free")
CHAL_DOSES = ("50", "200", "1000", "noise-free")
INPUT = dict(tile=CROP, out=192, kmax=2.2, rmin=6, rmax_frac=0.9, half_width=9)


# ============================================================================== image -> network input (universal spectrum)
def make_preprocessor(device, p=INPUT):
    """Returns pre(images (B,224,224), pixel_A, kV, Cs_mm) -> network input (B, 4, out, out).
    Steps: Hann-windowed power spectrum, log, subtract the smoothed rotational average (as train_ctf_cnn 'full'),
    resample onto the universal k* grid (|k*| ≤ kmax), keep only the valid ring band, normalise, add mask and position."""
    TILE, out, kmax = p["tile"], p["out"], p["kmax"]
    c = TILE // 2
    yy, xx = np.indices((TILE, TILE))
    r = np.hypot(xx - c, yy - c)
    r_int = np.floor(r + 0.5).astype(int)
    R = c
    A = np.zeros((R + 1, TILE * TILE), np.float32)
    for q in range(R + 1):
        m = (r_int == q).ravel(); A[q, m] = 1.0 / m.sum()
    S = np.zeros((R + 1, R + 1), np.float32)
    for q in range(R + 1):
        lo, hi = max(1, q - p["half_width"]), min(R, q + p["half_width"]); S[q, lo:hi + 1] = 1.0 / (hi - lo + 1)
    W = np.zeros((TILE * TILE, R + 1), np.float32)
    rr = np.minimum(r, R - 1).ravel(); r0 = np.minimum(R - 1, np.floor(rr)).astype(int); f = rr - r0
    W[np.arange(TILE * TILE), r0] = 1 - f; W[np.arange(TILE * TILE), r0 + 1] += f
    i = np.arange(TILE); win1 = 0.5 - 0.5 * np.cos(2 * np.pi * (i + 0.5) / TILE)
    u = ((np.arange(out) + 0.5) / out * 2 - 1).astype(np.float32)        # −1..1 across the output grid
    gx, gy = np.meshgrid(u, u)
    T = lambda a: torch.tensor(np.asarray(a, np.float32), device=device)
    A, S, W, win, coords = T(A), T(S), T(W), T(np.outer(win1, win1)), T(np.stack([gx, gy]))
    kstar = coords.permute(1, 2, 0) * kmax                                # (out, out, 2): k*x, k*y at each output pixel
    rmin, rmax = p["rmin"], p["rmax_frac"] * TILE / 2

    def pre(img, pixel_A, kV, Cs_mm):
        B = img.shape[0]
        col = lambda v: torch.as_tensor(v, dtype=torch.float32, device=device).reshape(-1).expand(B)
        img = img[:, -TILE:, -TILE:] if img.shape[-1] != TILE else img
        t = (img - img.mean((-2, -1), keepdim=True)) * win
        P = torch.fft.fftshift(torch.fft.fft2(t).abs() ** 2, dim=(-2, -1))
        L = torch.log(P + 1e-30).flatten(1)
        D = (L - ((L @ A.T) @ S.T) @ W.T).view(B, 1, TILE, TILE)
        V = col(kV) * 1e3
        lam = 12.2643 / torch.sqrt(V * (1 + 0.978476e-6 * V))                # Å (as wavelength_A)
        k_unit = (col(Cs_mm) * 1e7 * lam ** 3) ** 0.25                    # Å
        px_per_kstar = TILE * col(pixel_A) / k_unit                       # source pixels per unit of k*
        src = kstar[None] * px_per_kstar[:, None, None, None]             # (B, out, out, 2) offsets from the centre, px
        Rs = F.grid_sample(D, (2 * src + 1) / TILE, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
        rs = src.norm(dim=-1)
        mask = ((rs >= rmin) & (rs <= rmax)).float()
        n = mask.sum((-2, -1), keepdim=True).clamp(min=1)
        mean = (Rs * mask).sum((-2, -1), keepdim=True) / n
        std = (((Rs - mean) * mask) ** 2).sum((-2, -1), keepdim=True).div(n).sqrt().clamp(min=1e-6)
        Rs = (Rs - mean) / std * mask
        return torch.cat([Rs[:, None], mask[:, None], coords.expand(B, -1, -1, -1)], 1)
    return pre


# ============================================================================== the network
class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                                  nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        self.skip = nn.Identity() if stride == 1 and c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class ResNet(nn.Module):
    """As train_ctf_cnn.ResNet, with 4 input channels, a width multiplier and adjustable dropout."""
    def __init__(self, crop, blocks=(2, 2, 2, 2), width=1.0, hidden=512, dropout=0.1, c_in=4):
        super().__init__()
        widths = [max(16, int(round(w * width))) for w in (64, 128, 256, 512)]
        self.stem = nn.Sequential(nn.Conv2d(c_in, widths[0], 3, 2, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        layers, c = [], widths[0]
        for i, (n, w) in enumerate(zip(blocks, widths)):
            for j in range(n):
                layers.append(Block(c, w, 2 if (j == 0 and i > 0) else 1)); c = w
        self.features = nn.Sequential(*layers)
        side = crop // 2 ** len(widths)
        grid = 4 if side % 4 == 0 else side
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(grid), nn.Flatten(), nn.Linear(c * grid * grid, hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(hidden, 3))

    def forward(self, x):
        return self.head(self.features(self.stem(x)))


BLOCKS = {"resnet18": (2, 2, 2, 2), "resnet34": (3, 4, 6, 3)}


class Scaled(nn.Module):
    def __init__(self, net, device):
        super().__init__()
        self.net = net
        self.offset = torch.tensor(OFFSET, device=device)
        self.scale = torch.tensor(SCALE, device=device)

    def forward(self, x):
        return self.net(x).float() * self.scale + self.offset


def build(cfg, device):
    net = ResNet(INPUT["out"], BLOCKS[cfg["arch"]], cfg["width"], dropout=cfg["dropout"])
    return Scaled(net, device).to(device)


# ============================================================================== labels, noise, augmentation, scores
def target_star(lab):
    """(B, 3) universal targets: Δf*, A1*·cos2θ, A1*·sin2θ."""
    t = torch.deg2rad(2 * lab["astigmatism_deg"].float())
    a = lab["astig_star"].float()
    return torch.stack([lab["defocus_star"].float(), a * torch.cos(t), a * torch.sin(t)], 1)


def to_optics(v, df_unit_nm):
    """Universal vectors (N, 3) -> defocus nm, astigmatism nm, angle deg, for microscopes with these df_unit."""
    v, du = np.asarray(v, np.float64), np.asarray(df_unit_nm, np.float64)
    return v[:, 0] * du, np.hypot(v[:, 1], v[:, 2]) * du, np.degrees(np.arctan2(v[:, 2], v[:, 1])) / 2 % 180


def case_scores(pred_star, true_star):
    """The challenge's case score (score_analysis.case_score) after converting both to the 200 kV / 1.2 mm microscope."""
    (pd_, pa, pt), (td, ta, tt) = to_optics(pred_star, DF_UNIT_200), to_optics(true_star, DF_UNIT_200)
    g = lambda e, t: np.exp(-(e / t) ** 2)
    w = np.minimum(1, ta / 3)
    return 100 * g(pd_ - td, 5) * g(pa - ta, 3) * ((1 - w) + w * g(np.abs((pt - tt + 90) % 180 - 90), 10))


def add_noise(img, dose, generator=None):
    """Poisson noise at `dose` e⁻/px (dose 0 = noise-free)."""
    d = dose[:, None, None]
    noisy = torch.poisson(img / img.mean((-2, -1), keepdim=True) * d.clamp(min=1.0), generator=generator)
    return torch.where(d > 0, noisy, img)


def random_doses(n, cfg, device, generator):
    lo, hi = math.log(cfg["dose_min"]), math.log(cfg["dose_max"])
    dose = torch.exp(lo + (hi - lo) * torch.rand(n, device=device, generator=generator))
    return torch.where(torch.rand(n, device=device, generator=generator) < cfg["noise_free_fraction"], torch.zeros_like(dose), dose)


def detector_blur(img, cfg, generator):
    """A camera's point spread (MTF): Gaussian blur of random width, applied to part of the batch."""
    if cfg["mtf_fraction"] <= 0:
        return img
    B, n = img.shape[0], img.shape[-1]
    sig = cfg["mtf_max_sigma"] * torch.rand(B, device=img.device, generator=generator)
    sig = torch.where(torch.rand(B, device=img.device, generator=generator) < cfg["mtf_fraction"], sig, torch.zeros_like(sig))
    f = torch.fft.fftfreq(n, device=img.device)
    f2 = f[None, :] ** 2 + f[:, None] ** 2
    H = torch.exp(-2 * np.pi ** 2 * sig[:, None, None] ** 2 * f2)
    return torch.fft.ifft2(torch.fft.fft2(img) * H).real


def augment(img, y, generator):
    """Random flips / transpose with the labels changed to match (flip negates A1·sin2θ, transpose negates A1·cos2θ)."""
    for op, col in ((lambda t: t.flip(-1), 2), (lambda t: t.flip(-2), 2), (lambda t: t.transpose(-1, -2), 1)):
        m = torch.rand(img.shape[0], device=img.device, generator=generator) < 0.5
        img = torch.where(m[:, None, None], op(img), img)
        y[:, col] = torch.where(m, -y[:, col], y[:, col])
    return img, y


# ============================================================================== validation sets (regenerated from a seed, not stored on disk)
def make_validation(gen, n, kind, device, seed, cfg):
    """kind 'general': random microscopes on held-out specimen areas; 'challenge': the hackathon microscope and area.
    Returns dict with noisy images, microscope values, universal targets, dose labels and df_unit."""
    g = torch.Generator(device=device); g.manual_seed(seed)
    doses_lab = GEN_DOSES if kind == "general" else CHAL_DOSES
    r = Ranges(**cfg["ranges"]) if kind == "general" else Ranges.challenge()
    maps = None if kind == "general" else [gen.find_map("au", 20, 0, 0)]
    out = {k: [] for k in ("img", "pixel_A", "kV", "Cs_mm", "y", "df_unit")}
    doses = np.array([doses_lab[i % len(doses_lab)] for i in range(n)])
    for s in range(0, n, 128):
        k = min(128, n - s)
        img, lab = gen.random_batch(k, r, "val", generator=g, maps=maps)
        d = torch.tensor([0.0 if x == "noise-free" else float(x) for x in doses[s:s + k]], device=device)
        out["img"].append(add_noise(img, d, generator=g))
        for key in ("pixel_A", "kV", "Cs_mm"):
            out[key].append(lab[key].float())
        out["y"].append(target_star(lab)); out["df_unit"].append(lab["df_unit_nm"].float())
    v = {k: torch.cat(x) for k, x in out.items()}
    v["y"], v["df_unit"], v["doses"] = v["y"].cpu().numpy(), v["df_unit"].cpu().numpy(), doses
    return v


@torch.no_grad()
def predict(model, pre, imgs, pixel_A, kV, Cs_mm, batch=128):
    model.eval()
    out = []
    for s in range(0, len(imgs), batch):
        sl = slice(s, s + batch)
        out.append(model(pre(imgs[sl], pixel_A[sl], kV[sl], Cs_mm[sl])))
    return torch.cat(out).float().cpu().numpy()


def evaluate(model, pre, v):
    pred = predict(model, pre, v["img"], v["pixel_A"], v["kV"], v["Cs_mm"])
    s = case_scores(pred, v["y"])
    (pd_, pa, _), (td, ta, _) = to_optics(pred, v["df_unit"]), to_optics(v["y"], v["df_unit"])
    by_dose = {d: float(s[v["doses"] == d].mean()) for d in dict.fromkeys(v["doses"])}
    return float(s.mean()), by_dose, float(np.median(np.abs(pd_ - td))), float(np.median(np.abs(pa - ta)))


def load_test_set(folder):
    """The repo's 200-image challenge-style test set (200 kV, Cs 1.2 mm, 0.893 Å/px)."""
    cases = {r["case"]: r for r in csv.DictReader(open(os.path.join(folder, "cases.csv")))}
    truth = list(csv.DictReader(open(os.path.join(folder, "TRUTH.csv"))))
    imgs = np.stack([np.load(os.path.join(folder, cases[t["case"]]["file"]))["image"] for t in truth]).astype(np.float32)
    df = np.array([float(t["defocus_nm"]) for t in truth]); a1 = np.array([float(t["astigmatism_nm"]) for t in truth])
    th = np.radians(2 * np.array([float(t["astigmatism_deg"]) for t in truth]))
    y = np.stack([df, a1 * np.cos(th), a1 * np.sin(th)], 1) / DF_UNIT_200
    meta = [(float(cases[t["case"]].get("kV", 200)), float(cases[t["case"]].get("Cs_mm", 1.2)),
             float(cases[t["case"]].get("pixel_A", 0.8928571428571429))) for t in truth]
    return imgs, y, np.array([cases[t["case"]]["counts_per_px"] for t in truth]), [t["case"] for t in truth], np.array(meta)


# ============================================================================== using a trained model
def load_general_model(path, device=None):
    """Returns (model, pre, device) for a checkpoint saved by this script."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build(ck["config"], device)
    model.net.load_state_dict(ck["model"]); model.eval()
    return model, make_preprocessor(device, ck["config"].get("input", INPUT)), device


@torch.no_grad()
def estimate(model, pre, device, images, kV, Cs_mm, pixel_A):
    """images (N, 224, 224) (or larger: the bottom-right 224 px are used) and the microscope's kV, Cs (mm) and pixel
    size (Å) -> defocus nm (negative = underfocus), astigmatism nm, astigmatism angle deg."""
    x = torch.as_tensor(np.asarray(images, np.float32), device=device)
    if x.ndim == 2:
        x = x[None]
    N = len(x)
    full = lambda v: torch.full((N,), float(v), device=device) if np.isscalar(v) else torch.as_tensor(v, dtype=torch.float32, device=device)
    kv, cs, px = full(kV), full(Cs_mm), full(pixel_A)
    pred = predict(model, pre, x, px, kv, cs)
    du, _ = units(kv.cpu().numpy(), cs.cpu().numpy())
    return to_optics(pred, du)


# ============================================================================== training (used by both `train` and `tune`)
def run(cfg, device, gen, vals, trial=None, log=print):
    """Train with cfg. In `tune` (trial given) the schedule is warm-up + cosine over a fixed number of steps and the
    trial reports its validation score so the pruner can stop it. In `train` the schedule is warm-up, then a constant
    rate that drops ×lr_factor whenever validation stalls for lr_patience checks; training stops early when it has not
    improved by min_delta for `patience` checks. Returns the best general validation score."""
    amp = device.type == "cuda" and cfg["amp"]
    pre = make_preprocessor(device)
    model = build(cfg, device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps, warm = cfg["steps"], max(1, int(cfg["warmup_frac"] * cfg["steps"]))
    st = dict(step=0, best=-1.0, best_step=0, lr_scale=1.0, since_best=0, since_drop=0, history=[])
    out, name = cfg["out"], cfg["run_name"]
    best_path, last_path, hist_path = (os.path.join(out, f"{name}{s}") for s in (".pt", "_last.pt", "_history.csv"))
    g = torch.Generator(device=device); g.manual_seed(cfg["seed"] + 1)
    if trial is None and cfg.get("resume") and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.net.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); st = ck["state"]
        g.set_state(ck["generator"].cpu() if device.type != "cpu" else ck["generator"])
        log(f"resumed at step {st['step']} (best general validation {st['best']:.2f} at step {st['best_step']})")
    log(f"{cfg['arch']} ×{cfg['width']}, {n_params / 1e6:.1f} M parameters | batch {cfg['batch']} | up to {steps} steps "
        f"({steps * cfg['batch'] / 1e6:.0f} M images) | lr {cfg['lr']:.2e} | {'tuning trial' if trial else 'early stopping'}")
    ranges = Ranges(**cfg["ranges"])
    tol = torch.tensor(TOL_STAR, dtype=torch.float32, device=device)
    huber = nn.HuberLoss(delta=cfg["huber_delta"])
    t0, tb, losses, seen = time.time(), time.time(), [], 0

    def lr_now(step):
        if step < warm:
            return cfg["lr"] * (step + 1) / warm
        if trial is not None:                                       # fixed-length cosine for comparable trials
            return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        return cfg["lr"] * st["lr_scale"]

    stop_reason = "reached --steps"
    while st["step"] < steps:
        model.train()
        for grp in opt.param_groups:
            grp["lr"] = lr_now(st["step"])
        img, lab = gen.random_batch(cfg["batch"], ranges, "train", generator=g)
        y = target_star(lab)
        if cfg["augment"]:
            img, y = augment(img, y, g)
        img = detector_blur(add_noise(img, random_doses(cfg["batch"], cfg, device, g), generator=g), cfg, g)
        x = pre(img, lab["pixel_A"], lab["kV"], lab["Cs_mm"])
        if device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            pred = model(x)
        loss = huber(pred / tol, y / tol)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item()); st["step"] += 1; seen += cfg["batch"]

        out_of_time = cfg["max_hours"] and (time.time() - cfg["t_job"]) / 3600 > cfg["max_hours"]
        if st["step"] % cfg["val_every"] and st["step"] != steps and not out_of_time:
            continue
        gs, gd, gdf, ga = evaluate(model, pre, vals["general"])
        cs, cd, _, _ = evaluate(model, pre, vals["challenge"])
        rate = seen / (time.time() - tb)
        row = {"step": st["step"], "images_seen": st["step"] * cfg["batch"], "train_loss": float(np.mean(losses)),
               "val_general": gs, **{f"general_{d}": v for d, v in gd.items()}, "general_median_df_nm": gdf,
               "general_median_astig_nm": ga, "val_challenge": cs, **{f"challenge_{d}": v for d, v in cd.items()},
               "lr": lr_now(st["step"] - 1), "images_per_s": rate, "minutes": (time.time() - t0) / 60}
        st["history"].append(row)
        improved = gs > st["best"] + cfg["min_delta"]
        if gs > st["best"]:
            st["best"], st["best_step"] = gs, st["step"]
            if trial is None:
                torch.save({"model": model.net.state_dict(), "config": cfg_for_file(cfg), "step": st["step"],
                            "val_general": gs, "val_challenge": cs}, best_path)
        st["since_best"] = 0 if improved else st["since_best"] + 1
        st["since_drop"] = 0 if improved else st["since_drop"] + 1
        log(f"step {st['step']:7d}  loss {np.mean(losses):.3f}  general {gs:5.1f} ("
            + ", ".join(f"{d}: {v:.1f}" for d, v in gd.items()) + f"; median errors {gdf:.2f} / {ga:.2f} nm)  "
            f"challenge {cs:5.1f}  lr {row['lr']:.1e}  {rate:,.0f} img/s  {(time.time() - t0) / 60:.0f} min"
            + ("  *best*" if st["best_step"] == st["step"] else ""))
        losses, seen, tb = [], 0, time.time()

        if trial is not None:
            trial.report(gs, st["step"])
            trial.set_user_attr("val_challenge", cs)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
        else:
            with open(hist_path, "w", newline="") as f:
                w = csv.DictWriter(f, list(st["history"][-1])); w.writeheader(); w.writerows(st["history"])
            if st["step"] > warm and st["since_drop"] >= cfg["lr_patience"]:
                st["lr_scale"] *= cfg["lr_factor"]; st["since_drop"] = 0
                log(f"  validation has stalled for {cfg['lr_patience']} checks: learning rate × {cfg['lr_factor']}")
            torch.save({"model": model.net.state_dict(), "optimizer": opt.state_dict(), "state": st,
                        "generator": g.get_state(), "config": cfg_for_file(cfg)}, last_path)
            if st["step"] > warm and st["since_best"] >= cfg["patience"]:
                stop_reason = f"early stopping: no improvement > {cfg['min_delta']} for {cfg['patience']} checks"; break
            if st["lr_scale"] * cfg["lr"] < cfg["lr_min"]:
                stop_reason = f"early stopping: learning rate below {cfg['lr_min']:.0e}"; break
        if out_of_time:
            stop_reason = "--max-hours reached (continue with --resume)"; break
    log(f"stopped at step {st['step']}: {stop_reason}. Best general validation {st['best']:.2f} at step {st['best_step']}")
    return st["best"]


def cfg_for_file(cfg):
    return {k: v for k, v in cfg.items() if k not in ("t_job",)} | {"input": INPUT, "offset": OFFSET, "scale": SCALE,
                                                                    "universal": True, "df_unit_200_nm": DF_UNIT_200}


def predict_np(model, pre, device, imgs, pixel_A, kV, Cs_mm, batch=128):
    """predict() for images held in CPU memory (numpy), moved to the device a batch at a time."""
    T = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)
    return np.concatenate([predict(model, pre, T(imgs[s:s + batch]), T(pixel_A[s:s + batch]), T(kV[s:s + batch]),
                                   T(Cs_mm[s:s + batch])) for s in range(0, len(imgs), batch)])


def challenge_test(cfg, model, pre, device, log=print):
    """The repo's 200-image challenge-style test set (copy the ctf_test_set folder to the HPC; skipped if absent)."""
    if not os.path.exists(os.path.join(cfg["test_set"], "TRUTH.csv")):
        log("200-image challenge test set not found (pass --test-set): skipped"); return
    imgs, y, doses, names, meta = load_test_set(cfg["test_set"])
    pred = predict_np(model, pre, device, imgs, meta[:, 2], meta[:, 0], meta[:, 1])
    s = case_scores(pred, y)
    log(f"200-IMAGE CHALLENGE TEST SET: {s.mean():.1f}  ("
        + ", ".join(f"{d}: {s[doses == d].mean():.1f}" for d in CHAL_DOSES if (doses == d).any())
        + ")   challenge-only CNN: 99.4, TEM-view's reference fitter: 88.4")
    df_, a1_, th_ = to_optics(pred, DF_UNIT_200)
    with open(os.path.join(cfg["out"], f"{cfg['run_name']}_test_predictions.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg"])
        w.writerows(zip(names, df_.round(2), a1_.round(2), th_.round(2)))


# ---------------------------------------------------------------------------- the 1000-image general test set
TEST_DOSES = ("10", "50", "200", "1000", "noise-free")
_U = DF_UNIT_200
REGIMES = {                                          # Δf* ranges (at 200 kV / 1.2 mm: nm = Δf* × 54.9)
    "underfocus (challenge range)": (-150 / _U, -20 / _U),
    "deep underfocus": (-5.5, -150 / _U),
    "near focus": (-20 / _U, 0.0),
    "overfocus": (0.0, 1.5),
}
# (stratum, number of images, specimen areas, how the optics are drawn)
TEST_DESIGN = [("challenge microscope, new areas", 200, "au20", "challenge")] + \
              [(f"any microscope: {r}", 150, "test", r) for r in REGIMES] + \
              [("unseen pixel size (1.56 Å)", 100, "unseen_pixel", "all"),
               ("unseen specimen (MAPbBr3)", 100, "unseen_specimen", "all")]


def make_general_test_set(gen, device, seed=2026, fraction=1.0):
    """1000 images (with fraction=1) from specimen areas used by nothing else, laid out by TEST_DESIGN.
    Returns images (N, 224, 224) float32 and a list of per-case dicts (microscope, truth, stratum)."""
    g = torch.Generator(device=device); g.manual_seed(seed)
    pools = {"test": [i for i, a in enumerate(gen.areas) if a["split"] == "test" and not a.get("tag")],
             "au20": [i for i, a in enumerate(gen.areas) if a["split"] == "test" and not a.get("tag") and a["specimen"] == "au" and a["fov_nm"] == 20],
             "unseen_pixel": [i for i, a in enumerate(gen.areas) if a.get("tag") == "unseen_pixel"],
             "unseen_specimen": [i for i, a in enumerate(gen.areas) if a.get("tag") == "unseen_specimen"]}
    imgs, rows = [], []
    blur_cfg = {"mtf_fraction": 0.5, "mtf_max_sigma": 0.6}
    for stratum, n, pool, how in TEST_DESIGN:
        n = max(1, int(round(n * fraction)))
        if how == "challenge":
            r, levels = Ranges.challenge(), CHAL_DOSES
        elif how == "all":
            r, levels = Ranges(), TEST_DOSES
        else:
            lo, hi = REGIMES[how]
            r, levels = Ranges(defocus_star=(lo, hi), overfocus_fraction=1.0 if lo >= 0 else 0.0), TEST_DOSES
        for s in range(0, n, 100):
            k = min(100, n - s)
            img, lab = gen.random_batch(k, r, maps=pools[pool], generator=g)
            doses = [levels[(s + i) % len(levels)] for i in range(k)]
            d = torch.tensor([0.0 if x == "noise-free" else float(x) for x in doses], device=device)
            img = add_noise(img, d, generator=g)
            sig = torch.zeros(k, device=device)
            if how != "challenge":                                    # camera blur on half, as in training
                sig = blur_cfg["mtf_max_sigma"] * torch.rand(k, device=device, generator=g)
                sig = torch.where(torch.rand(k, device=device, generator=g) < blur_cfg["mtf_fraction"], sig, torch.zeros_like(sig))
                f = torch.fft.fftfreq(img.shape[-1], device=device)
                H = torch.exp(-2 * np.pi ** 2 * sig[:, None, None] ** 2 * (f[None, :] ** 2 + f[:, None] ** 2))
                img = torch.fft.ifft2(torch.fft.fft2(img) * H).real
            imgs.append(img.float().cpu().numpy())
            L = {key: v.cpu().double().numpy() for key, v in lab.items()}
            for i in range(k):
                a = gen.areas[int(L["map"][i])]
                rows.append({"case": f"gen-test-{len(rows):04d}", "stratum": stratum, "specimen": a["specimen"],
                             "area": f"{a['specimen']}_fov{a['fov_nm']}_{a['dx_nm']}_{a['dy_nm']}",
                             "kV": round(L["kV"][i], 3), "Cs_mm": round(L["Cs_mm"][i], 4), "pixel_A": round(L["pixel_A"][i], 6),
                             "counts_per_px": doses[i], "focal_spread_A": round(L["focal_spread_A"][i], 3),
                             "convergence_mrad": round(L["convergence_mrad"][i], 4), "camera_blur_px": round(float(sig[i]), 3),
                             "defocus_nm": round(L["defocus_nm"][i], 3), "astigmatism_nm": round(L["astigmatism_nm"][i], 3),
                             "astigmatism_deg": round(L["astigmatism_deg"][i], 3),
                             "defocus_star": round(L["defocus_star"][i], 5), "astig_star": round(L["astig_star"][i], 5),
                             "df_unit_nm": round(L["df_unit_nm"][i], 4)})
    return np.concatenate(imgs), rows


TRUTH_COLS = ("case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "defocus_star", "astig_star", "df_unit_nm")


def general_test_set(folder, gen, device, fraction=1.0, log=print):
    """Load the general test set from `folder`, or build it there (once) if it is not there yet. Building it once
    and loading it afterwards means every run and every model is scored on exactly the same images."""
    if os.path.exists(os.path.join(folder, "TRUTH.csv")):
        cases = list(csv.DictReader(open(os.path.join(folder, "cases.csv"))))
        truth = {r["case"]: r for r in csv.DictReader(open(os.path.join(folder, "TRUTH.csv")))}
        rows = [{**c, **truth[c["case"]]} for c in cases]
        imgs = np.load(os.path.join(folder, "images.npz"))["images"]
        log(f"general test set: {len(rows)} images loaded from {os.path.basename(folder)}/")
        return imgs, rows
    t = time.time()
    imgs, rows = make_general_test_set(gen, device, fraction=fraction)
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, "images.npz"), images=imgs)
    case_cols = [k for k in rows[0] if k not in TRUTH_COLS[1:]]
    for name, cols in (("cases.csv", case_cols), ("TRUTH.csv", TRUTH_COLS)):
        with open(os.path.join(folder, name), "w", newline="") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    size = os.path.getsize(os.path.join(folder, "images.npz")) / 1e6
    log(f"general test set: built {len(rows)} images in {time.time() - t:.0f} s and saved to {os.path.basename(folder)}/ ({size:.0f} MB)")
    return imgs, rows


def _bin(v, edges, fmt):
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= v < hi or (hi == edges[-1] and v == hi):
            return fmt.format(lo, hi)
    return "other"


def test_groups(r):
    """The groupings the general test is reported by."""
    dfs, a1s = float(r["defocus_star"]), float(r["astig_star"])
    regime = next((k for k, (lo, hi) in REGIMES.items() if lo <= dfs <= hi), "other")
    return {"stratum": r["stratum"], "dose (e⁻/px)": r["counts_per_px"], "defocus regime": regime,
            "kV": _bin(float(r["kV"]), [60, 120, 180, 240, 300], "{}–{}"),
            "Cs (mm)": _bin(float(r["Cs_mm"]), [0.5, 1.0, 2.0, 3.0], "{}–{}"),
            "pixel (Å)": f"{float(r['pixel_A']):.2f}",
            "astigmatism A1*": _bin(a1s, [0, 0.15, 0.75, 1.5], "{}–{}"),
            "specimen": r["specimen"], "camera blur": "yes" if float(r["camera_blur_px"]) > 0 else "no"}


def general_report(preds, rows, out_csv, log=print):
    """Scores (challenge formula, converted to the 200 kV / 1.2 mm microscope), median errors in nm, and failures
    (score < 50), overall and by every grouping in test_groups. preds: {model name: (N, 3) universal predictions}."""
    y = np.array([[float(r["defocus_star"]), 0, 0] for r in rows])
    th = np.radians(2 * np.array([float(r["astigmatism_deg"]) for r in rows]))
    a = np.array([float(r["astig_star"]) for r in rows])
    y[:, 1], y[:, 2] = a * np.cos(th), a * np.sin(th)
    du = np.array([float(r["df_unit_nm"]) for r in rows])
    groups = [test_groups(r) for r in rows]
    stats = {}
    for name, p in preds.items():
        s = case_scores(p, y)
        (pd_, pa, _), (td, ta, _) = to_optics(p, du), to_optics(y, du)
        stats[name] = (s, np.abs(pd_ - td), np.abs(pa - ta))
    table = []
    keys = [("all", "all")] + [(g, v) for g in groups[0] for v in sorted(dict.fromkeys(x[g] for x in groups))]
    for g, v in keys:
        m = np.ones(len(rows), bool) if g == "all" else np.array([x[g] == v for x in groups])
        row = {"group": g, "value": v, "n": int(m.sum())}
        for name, (s, edf, ea) in stats.items():
            row |= {f"{name}_score": round(float(s[m].mean()), 2), f"{name}_median_defocus_err_nm": round(float(np.median(edf[m])), 2),
                    f"{name}_median_astig_err_nm": round(float(np.median(ea[m])), 2), f"{name}_failures": int((s[m] < 50).sum())}
        table.append(row)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0])); w.writeheader(); w.writerows(table)
    names = list(preds)
    log(f"\nGENERAL TEST SET ({len(rows)} images, specimen areas never used in training or validation)")
    log(f"{'':51s}" + "".join(f"   {n[:24]:>24s}" for n in names))
    log(f"{'group':51s}" + "".join(f"   {'score':>6s} {'df/astig err':>12s} {'fail':>4s}" for _ in names))
    last = None
    for t in table:
        if t["group"] != last:
            log(f"-- {t['group']}"); last = t["group"]
        log(f"   {str(t['value'])[:43]:43s} {t['n']:4d}" + "".join(
            f"   {t[f'{n}_score']:6.1f} {t[f'{n}_median_defocus_err_nm']:6.1f}/{t[f'{n}_median_astig_err_nm']:<5.1f} {t[f'{n}_failures']:4d}" for n in names))
    log(f"(score: challenge formula after converting to 200 kV / 1.2 mm; errors: medians in nm; fail: cases scoring < 50)\n"
        f"saved {os.path.basename(out_csv)}")
    return stats


def old_model_predictions(path, device, imgs, rows):
    """The challenge-only CNN (train_ctf_cnn.py) on the same images, converted to universal units. It knows nothing
    about the microscope, so off the challenge microscope it is expected to fail: that is the comparison."""
    import train_ctf_cnn as tc
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["config"]
    pre = tc.make_preprocessor(c.get("input", "full"), device)
    model = tc.Scaled(tc.build_model(c.get("arch", "resnet18"), tc.INPUTS[c.get("input", "full")]["crop"]), device).to(device)
    model.net.load_state_dict(ck["model"]); model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), 128):
            out.append(model(pre(torch.as_tensor(imgs[s:s + 128], device=device))).float().cpu().numpy())
    v = np.concatenate(out)                                         # nm: defocus, A1·cos2θ, A1·sin2θ
    return v / np.array([float(r["df_unit_nm"]) for r in rows])[:, None]


def final_test(cfg, device, gen=None, log=print):
    """Everything after training: the general test set (built here on first use), the 200-image challenge test set,
    and the same general test for the challenge-only model if it is found."""
    model, pre, _ = load_general_model(os.path.join(cfg["out"], f"{cfg['run_name']}.pt"), device)
    gen = gen or GeneralCTFGenerator(cfg["maps"], device=device)
    imgs, rows = general_test_set(cfg["general_test_set"], gen, device, cfg["general_test_fraction"], log)
    meta = np.array([[float(r["pixel_A"]), float(r["kV"]), float(r["Cs_mm"])] for r in rows])
    preds = {cfg["run_name"]: predict_np(model, pre, device, imgs, meta[:, 0], meta[:, 1], meta[:, 2])}
    if cfg["old_model"] and os.path.exists(cfg["old_model"]):
        try:
            preds["challenge-only CNN"] = old_model_predictions(cfg["old_model"], device, imgs, rows)
        except Exception as e:                                      # noqa: BLE001
            log(f"(could not run the challenge-only model for comparison: {e})")
    general_report(preds, rows, os.path.join(cfg["out"], f"{cfg['run_name']}_general_test_report.csv"), log)
    p = preds[cfg["run_name"]]
    df_, a1_, th_ = to_optics(p, np.array([float(r["df_unit_nm"]) for r in rows]))
    with open(os.path.join(cfg["out"], f"{cfg['run_name']}_general_test_predictions.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg"])
        w.writerows(zip([r["case"] for r in rows], df_.round(2), a1_.round(2), th_.round(2)))
    challenge_test(cfg, model, pre, device, log)


# ============================================================================== Optuna
def journal_storage(path):
    import optuna
    from optuna.storages.journal import JournalFileBackend
    return optuna.storages.JournalStorage(JournalFileBackend(path))


def suggest(trial, cfg):
    """The search space."""
    c = dict(cfg)
    c["lr"] = trial.suggest_float("lr", 2e-4, 3e-3, log=True)
    c["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    c["batch"] = trial.suggest_categorical("batch", [64, 128, 256])
    c["arch"] = trial.suggest_categorical("arch", ["resnet18", "resnet34"])
    c["width"] = trial.suggest_categorical("width", [0.5, 1.0, 1.5])
    c["dropout"] = trial.suggest_float("dropout", 0.0, 0.3)
    c["warmup_frac"] = trial.suggest_float("warmup_frac", 0.01, 0.1)
    c["huber_delta"] = trial.suggest_float("huber_delta", 0.3, 3.0, log=True)
    c["noise_free_fraction"] = trial.suggest_float("noise_free_fraction", 0.05, 0.3)
    c["steps"] = max(1, cfg["trial_images"] // c["batch"])
    c["val_every"] = max(1, c["steps"] // cfg["trial_checks"])
    return c


TUNED = ("lr", "weight_decay", "batch", "arch", "width", "dropout", "warmup_frac", "huber_delta", "noise_free_fraction")


def tune(cfg, device, gen, vals):
    import optuna
    os.makedirs(cfg["out"], exist_ok=True)
    storage = journal_storage(os.path.join(cfg["out"], f"{cfg['study_name']}.journal"))
    pruner = (optuna.pruners.HyperbandPruner(min_resource=1, max_resource=cfg["trial_checks"])
              if cfg["pruner"] == "hyperband" else optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0, interval_steps=1))
    study = optuna.create_study(study_name=cfg["study_name"], storage=storage, direction="maximize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(multivariate=True, group=True), pruner=pruner)
    if not study.trials:   # start from the settings that worked for the challenge model
        study.enqueue_trial({"lr": 1e-3, "weight_decay": 1e-4, "batch": 128, "arch": "resnet18", "width": 1.0, "dropout": 0.1,
                             "warmup_frac": 0.1, "huber_delta": 1.0, "noise_free_fraction": 0.2})

    def objective(trial):
        c = suggest(trial, cfg)
        c["run_name"] = f"{cfg['study_name']}_trial{trial.number}"
        print(f"\n=== trial {trial.number}: " + ", ".join(f"{k}={trial.params[k]}" for k in TUNED), flush=True)
        return run(c, device, gen, vals, trial=trial, log=lambda s: print(s, flush=True))

    def out_of_time(study, trial):
        if cfg["max_hours"] and (time.time() - cfg["t_job"]) / 3600 > cfg["max_hours"]:
            study.stop()
    study.optimize(objective, n_trials=cfg["n_trials"], callbacks=[out_of_time], catch=(RuntimeError,))
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"\n{len(study.trials)} trials in the study, {len(done)} complete")
    if done:
        b = study.best_trial
        print(f"best: trial {b.number}, general validation {b.value:.2f}: {b.params}")
        with open(os.path.join(cfg["out"], f"{cfg['study_name']}_trials.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["trial", "state", "val_general", "val_challenge", *TUNED])
            for t in study.trials:
                w.writerow([t.number, t.state.name, t.value, t.user_attrs.get("val_challenge"), *(t.params.get(k) for k in TUNED)])


# ============================================================================== command line
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "tune", "test"])
    ap.add_argument("--run-name", default="general")
    ap.add_argument("--out", default=os.path.join(HERE, "models"))
    ap.add_argument("--maps", default=DEFAULT_MAPS)
    # model and optimiser (tune searches these; train uses these or --from-study)
    ap.add_argument("--arch", choices=list(BLOCKS), default="resnet18")
    ap.add_argument("--width", type=float, default=1.0, help="channel multiplier (1.0 = standard ResNet widths)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3, help="peak learning rate")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.02, help="train: warm-up as a share of --steps")
    ap.add_argument("--huber-delta", type=float, default=1.0, help="in tolerance units")
    # how long, and early stopping
    ap.add_argument("--steps", type=int, default=1_000_000, help="train: upper limit; early stopping normally ends sooner")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=15, help="train: stop after this many checks without improvement")
    ap.add_argument("--min-delta", type=float, default=0.02, help="train: smallest gain in validation score that counts")
    ap.add_argument("--lr-patience", type=int, default=5, help="train: checks without improvement before the rate drops")
    ap.add_argument("--lr-factor", type=float, default=0.3)
    ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--max-hours", type=float, default=None, help="stop cleanly before the job's time limit")
    ap.add_argument("--resume", action="store_true", help="train: continue from <out>/<run-name>_last.pt")
    # data
    ap.add_argument("--dose-min", type=float, default=5.0)
    ap.add_argument("--dose-max", type=float, default=5000.0)
    ap.add_argument("--noise-free-fraction", type=float, default=0.15)
    ap.add_argument("--mtf-fraction", type=float, default=0.5, help="share of images blurred by a camera point spread")
    ap.add_argument("--mtf-max-sigma", type=float, default=0.6, help="px")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--ranges", default=None, help='JSON overriding gpu_ctf_images_general.Ranges, e.g. \'{"kV": [80, 300]}\'')
    ap.add_argument("--val-size", type=int, default=2000, help="images in the general validation set")
    ap.add_argument("--challenge-val-size", type=int, default=1000)
    ap.add_argument("--test-set", default=os.path.join(os.path.dirname(HERE), "ctf_test_set"),
                    help="the repo's 200-image challenge test set (copy it to the HPC to include it; skipped if absent)")
    ap.add_argument("--general-test-set", default=None, help="folder of the 1000-image general test set: built there on first use, loaded afterwards (default <out>/general_test_set)")
    ap.add_argument("--general-test-fraction", type=float, default=1.0, help="scale its size (only for quick checks)")
    ap.add_argument("--old-model", default=OLD_MODEL,
                    help="the challenge-only CNN, scored on the same general test set for comparison (skipped if absent)")
    # Optuna
    ap.add_argument("--study-name", default="ctf_general")
    ap.add_argument("--from-study", default=None, help="train: use the best settings of this study (in --out)")
    ap.add_argument("--n-trials", type=int, default=20, help="tune: trials for this worker")
    ap.add_argument("--trial-images", type=int, default=3_000_000, help="tune: images per trial")
    ap.add_argument("--trial-checks", type=int, default=10, help="tune: validation checks per trial (pruning points)")
    ap.add_argument("--pruner", choices=["median", "hyperband"], default="median")
    ap.add_argument("--amp", choices=["on", "off"], default="on", help="bfloat16 mixed precision on CUDA")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    ranges = {**Ranges().__dict__, **(json.loads(a.ranges) if a.ranges else {})}
    cfg = {k.replace("-", "_"): v for k, v in vars(a).items()} | {"ranges": ranges, "augment": not a.no_augment,
                                                                  "amp": a.amp == "on", "t_job": time.time(),
                                                                  "general_test_set": a.general_test_set or os.path.join(a.out, "general_test_set")}
    if a.command == "train" and a.from_study:
        import optuna
        study = optuna.load_study(study_name=a.from_study, storage=journal_storage(os.path.join(a.out, f"{a.from_study}.journal")))
        cfg.update(study.best_trial.params)
        print(f"settings from study {a.from_study}, trial {study.best_trial.number} (general validation {study.best_value:.2f}): "
              f"{study.best_trial.params}")

    gen = GeneralCTFGenerator(a.maps, device=device)
    if a.command == "test":                       # score an existing model: python train_ctf_cnn_general.py test --run-name X
        final_test(cfg, device, gen)
        return
    if a.command == "train":                      # build the general test set now (once), so a problem shows up early
        general_test_set(cfg["general_test_set"], gen, device, a.general_test_fraction)
    print(f"device {device} | {len(gen.split['train'])} training and {len(gen.split['val'])} held-out specimen areas | "
          f"kV {ranges['kV']}, Cs {ranges['Cs_mm']} mm, Δf* {ranges['defocus_star']}, A1* ≤ {ranges['astig_star_max']}, "
          f"dose {a.dose_min:g}–{a.dose_max:g} e⁻/px", flush=True)
    vals = {"general": make_validation(gen, a.val_size, "general", device, 12345, cfg),
            "challenge": make_validation(gen, a.challenge_val_size, "challenge", device, 54321, cfg)}
    print(f"validation: {a.val_size} general (held-out areas, random microscopes), {a.challenge_val_size} challenge-microscope images",
          flush=True)
    if a.command == "tune":
        tune(cfg, device, gen, vals)
    else:
        run(cfg, device, gen, vals, log=lambda s: print(s, flush=True))
        final_test(cfg, device, gen)


if __name__ == "__main__":
    main()
