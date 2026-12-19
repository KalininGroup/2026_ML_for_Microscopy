"""Train a CNN to estimate defocus and astigmatism, on images generated on the GPU as it trains (none are stored).

Every training step draws brand-new optics, makes the noise-free images from the exit wave (gpu_ctf_images.py), adds
Poisson noise at a random dose, computes the power spectra and trains on them. So the training data is unlimited and
the only data file needed is exit_wave_au_20nm.npz (1 MB).

The network predicts defocus, A1·cos 2θ and A1·sin 2θ (A1 = astigmatism, θ = its angle). Errors are measured in units
of the challenge scorer's tolerances (5 nm, 3 nm, 3 nm). Progress is checked on a fixed validation set that is
regenerated from a seed (not stored), and scored with the challenge's own formula.

Files needed in one folder: this script, gpu_ctf_images.py, exit_wave_au_20nm.npz. Python with numpy and PyTorch.
Optional: the 200-image test set (the repo's ctf_test_set folder, 20 MB) for a final score against the reference fitter.

Examples
    python train_ctf_cnn.py --steps 200 --val-every 50 --run-name try            # a quick check that everything works
    python train_ctf_cnn.py --arch resnet18 --input full --steps 100000 --run-name r18_full --max-hours 7.5
    python train_ctf_cnn.py --arch small --input tiles --run-name small_tiles      # the same network as Part_A_1_local_CNN.ipynb
    python train_ctf_cnn.py --run-name r18_full --resume                          # carry on from where a job stopped

Comparing model sizes: run the same --steps (or --max-hours) with --arch small, resnet18 and resnet34 as separate jobs
and compare their validation scores in <out>/<run-name>_history.csv.

Example SLURM job (partition, module and account names differ between clusters; ask your HPC team):
    #!/bin/bash
    #SBATCH --job-name=ctf-cnn
    #SBATCH --gres=gpu:1
    #SBATCH --cpus-per-task=8
    #SBATCH --mem=32G
    #SBATCH --time=08:00:00
    module load <your cluster's Python / CUDA module>
    python train_ctf_cnn.py --arch resnet18 --input full --steps 100000 --max-hours 7.5 --run-name r18_full

Outputs, in --out (default: ./models):
    <run>.pt                 the best model so far (by validation score); loads in Part_A_1_local_CNN.ipynb when the
                             notebook's network matches (arch small, input tiles)
    <run>_last.pt            the latest state, for --resume
    <run>_history.csv        one row per validation check
    <run>_test_predictions.csv   predictions for the 200 test images, if the test set is found
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gpu_ctf_images import CTFImageGenerator, DEFAULT_EXIT_WAVE  # noqa: E402

PIXEL_A = 0.8928571428571429
# targets are defocus, A1·cos2θ, A1·sin2θ (nm); the network works with numbers of order 1
OFFSET, SCALE = (-77.5, 0.0, 0.0), (42.0, 20.0, 20.0)
VAL_DOSES = ("50", "200", "1000", "noise-free")


# ============================================================================== image -> network input (power spectrum)
INPUTS = {
    # tiles: as TEM-view's fitter and Part_A_1_local_CNN.ipynb: 4 overlapping 128-px tiles, band radius 4–54 px, 112-px crop
    "tiles": dict(tile=128, corners=[(0, 0), (64, 0), (0, 64), (64, 64)], rmin=4, rmax=54, half_width=5, crop=112),
    # full: the whole 224-px image, so frequency is sampled 1.75× more finely; the same band in Å⁻¹ (0.035–0.47)
    "full": dict(tile=224, corners=[(0, 0)], rmin=7, rmax=95, half_width=9, crop=192),
}


def make_preprocessor(kind, device):
    """Returns a function: noisy images (B, 224, 224) -> network input (B, 3, crop, crop).
    Steps: windowed power spectrum (summed over tiles), log, subtract the smoothed rotational average, keep the ring
    band, normalise, crop, and add two channels with each pixel's x and y position."""
    p = INPUTS[kind]
    TILE, crop = p["tile"], p["crop"]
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
    band = ((r >= p["rmin"]) & (r <= p["rmax"])).astype(np.float32)
    i = np.arange(TILE); win1 = 0.5 - 0.5 * np.cos(2 * np.pi * (i + 0.5) / TILE)
    cy, cx = (np.indices((crop, crop)) - crop // 2) / (crop // 2)
    T = lambda a: torch.tensor(np.asarray(a, np.float32), device=device)
    A, S, W, band, win, coords = T(A), T(S), T(W), T(band), T(np.outer(win1, win1)), T(np.stack([cx, cy]))
    lo = c - crop // 2

    def network_input(img):
        tiles = torch.stack([img[:, y:y + TILE, x:x + TILE] for x, y in p["corners"]], 1)
        tiles = (tiles - tiles.mean((-2, -1), keepdim=True)) * win
        P = torch.fft.fftshift((torch.fft.fft2(tiles).abs() ** 2).sum(1), dim=(-2, -1))
        L = torch.log(P + 1e-30).flatten(1)
        D = (L - ((L @ A.T) @ S.T) @ W.T).view(-1, TILE, TILE)
        n = band.sum()
        mean = (D * band).sum((-2, -1), keepdim=True) / n
        std = (((D - mean) * band) ** 2).sum((-2, -1), keepdim=True).div(n).sqrt()
        D = ((D - mean) / std * band)[:, lo:lo + crop, lo:lo + crop]
        return torch.cat([D[:, None], coords.expand(D.shape[0], -1, -1, -1)], 1)
    return network_input


# ============================================================================== the networks
class SmallCNN(nn.Module):
    """The network of Part_A_1_local_CNN.ipynb (same layer names, so checkpoints are interchangeable)."""
    def __init__(self, crop, widths=(16, 32, 64, 128), hidden=256):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers += [nn.Conv2d(c_in, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(),
                       nn.Conv2d(w, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = w
        side = crop // 2 ** len(widths)
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c_in * side * side, hidden), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(hidden, 3))

    def forward(self, x):
        return self.head(self.features(x))


class Block(nn.Module):
    """A ResNet basic block: two 3×3 convolutions plus a shortcut that adds the input back."""
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                                  nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        self.skip = nn.Identity() if stride == 1 and c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class ResNet(nn.Module):
    """ResNet-18/34 layout for a 3-channel spectrum. The end keeps a coarse grid (4 × 4, or 7 × 7 for the 112-px
    'tiles' input) rather than pooling to 1 × 1, so the head still knows roughly where the features are: for rings,
    position (radius) carries the defocus. The grid depends only on the input size, so a model is the same on any device."""
    def __init__(self, crop, blocks=(2, 2, 2, 2), widths=(64, 128, 256, 512), hidden=512):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 2, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        layers, c_in = [], widths[0]
        for i, (n, w) in enumerate(zip(blocks, widths)):
            for j in range(n):
                layers.append(Block(c_in, w, 2 if (j == 0 and i > 0) else 1)); c_in = w
        self.features = nn.Sequential(*layers)
        side = crop // 2 ** len(widths)                          # 112 -> 7, 192 -> 12
        grid = 4 if side % 4 == 0 else side                      # pools evenly (needed on Apple GPUs)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(grid), nn.Flatten(), nn.Linear(c_in * grid * grid, hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(0.1), nn.Linear(hidden, 3))

    def forward(self, x):
        return self.head(self.features(self.stem(x)))


def build_model(arch, crop):
    if arch == "small":
        return SmallCNN(crop)
    if arch == "resnet18":
        return ResNet(crop, (2, 2, 2, 2))
    if arch == "resnet34":
        return ResNet(crop, (3, 4, 6, 3))
    raise ValueError(arch)


class Scaled(nn.Module):
    """Wraps a network so its outputs come out in nm. The offset and scale are not saved in the state dict, so a
    'small' checkpoint loads straight into notebook 1's CTFNet."""
    def __init__(self, net, device):
        super().__init__()
        self.net = net
        self.offset = torch.tensor(OFFSET, device=device)
        self.scale = torch.tensor(SCALE, device=device)

    def forward(self, x):
        return self.net(x).float() * self.scale + self.offset


# ============================================================================== noise, augmentation, scoring
def to_vector(labels):
    """(B, 3) defocus, A1, θ (deg) -> defocus, A1·cos2θ, A1·sin2θ."""
    t = torch.deg2rad(2 * labels[:, 2])
    return torch.stack([labels[:, 0], labels[:, 1] * torch.cos(t), labels[:, 1] * torch.sin(t)], 1)


def to_optics(v):
    v = np.asarray(v, np.float64)
    return v[:, 0], np.hypot(v[:, 1], v[:, 2]), np.degrees(np.arctan2(v[:, 2], v[:, 1])) / 2 % 180


def case_scores(pred, true):
    """The challenge's case score (score_analysis.case_score), vectorised; inputs are (N, 3) vectors."""
    (pd_, pa, pt), (td, ta, tt) = to_optics(pred), to_optics(true)
    g = lambda e, t: np.exp(-(e / t) ** 2)
    w = np.minimum(1, ta / 3)
    return 100 * g(pd_ - td, 5) * g(pa - ta, 3) * ((1 - w) + w * g(np.abs((pt - tt + 90) % 180 - 90), 10))


def add_noise(img, dose, generator=None):
    """Poisson noise as in the challenge: scale each image to a mean of `dose` e⁻/px; dose 0 = leave noise-free."""
    d = dose[:, None, None]
    noisy = torch.poisson(img / img.mean((-2, -1), keepdim=True) * d.clamp(min=1.0), generator=generator)
    return torch.where(d > 0, noisy, img)


def random_doses(n, args, device, generator):
    u = torch.rand(n, device=device, generator=generator)
    lo, hi = np.log(args.dose_min), np.log(args.dose_max)
    dose = torch.exp(lo + (hi - lo) * torch.rand(n, device=device, generator=generator))
    return torch.where(u < args.noise_free_fraction, torch.zeros_like(dose), dose)


def augment(img, y, generator):
    """Random flips / transpose of the image, with the astigmatism labels changed to match:
    a flip negates A1·sin2θ, a transpose negates A1·cos2θ (checked against the CTF model)."""
    for op, col in ((lambda t: t.flip(-1), 2), (lambda t: t.flip(-2), 2), (lambda t: t.transpose(-1, -2), 1)):
        m = torch.rand(img.shape[0], device=img.device, generator=generator) < 0.5
        img = torch.where(m[:, None, None], op(img), img)
        y[:, col] = torch.where(m, -y[:, col], y[:, col])
    return img, y


# ============================================================================== validation and test sets (regenerated, not stored)
def make_validation(gen, pre, n, args, device, seed):
    """A fixed validation set: the same optics and the same noise every time, from `seed`. Doses cycle through the
    challenge's own levels. Returns the network inputs (n, 3, crop, crop), true vectors (n, 3) and dose labels."""
    g = torch.Generator(device=device); g.manual_seed(seed)
    X, Y, doses = [], [], np.array([VAL_DOSES[i % 4] for i in range(n)])
    for s in range(0, n, 256):
        k = min(256, n - s)
        img, lab = gen.random_batch(k, tuple(args.defocus_range), tuple(args.astig_range), generator=g)
        d = torch.tensor([0.0 if x == "noise-free" else float(x) for x in doses[s:s + k]], device=device)
        X.append(pre(add_noise(img, d, generator=g)))
        Y.append(to_vector(lab))
    return torch.cat(X), torch.cat(Y).cpu().numpy(), doses


def load_test_set(folder):
    """The repo's 200-image test set: images, true vectors, dose labels and case names (needs no pandas)."""
    cases = {r["case"]: r for r in csv.DictReader(open(os.path.join(folder, "cases.csv")))}
    truth = list(csv.DictReader(open(os.path.join(folder, "TRUTH.csv"))))
    imgs = np.stack([np.load(os.path.join(folder, cases[t["case"]]["file"]))["image"] for t in truth]).astype(np.float32)
    lab = torch.tensor([[float(t["defocus_nm"]), float(t["astigmatism_nm"]), float(t["astigmatism_deg"])] for t in truth])
    return imgs, to_vector(lab).numpy(), np.array([cases[t["case"]]["counts_per_px"] for t in truth]), [t["case"] for t in truth]


@torch.no_grad()
def predict(model, X, batch=256):
    model.eval()
    return torch.cat([model(X[s:s + batch]) for s in range(0, len(X), batch)]).float().cpu().numpy()


def report(pred, true, doses):
    s = case_scores(pred, true)
    return s.mean(), {d: s[doses == d].mean() for d in VAL_DOSES if (doses == d).any()}


# ============================================================================== training
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="cnn_hpc")
    ap.add_argument("--out", default=os.path.join(HERE, "models"))
    ap.add_argument("--exit-wave", default=DEFAULT_EXIT_WAVE)
    ap.add_argument("--arch", choices=["small", "resnet18", "resnet34"], default="resnet18")
    ap.add_argument("--input", choices=list(INPUTS), default="full")
    ap.add_argument("--steps", type=int, default=100000, help="training steps (each a new batch of new images)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3, help="peak learning rate (one-cycle schedule)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-size", type=int, default=2000)
    ap.add_argument("--val-every", type=int, default=1000, help="steps between validation checks / saves")
    ap.add_argument("--defocus-range", type=float, nargs=2, default=[-150.0, -5.0], help="nm (the simulator stops at -150)")
    ap.add_argument("--astig-range", type=float, nargs=2, default=[0.0, 50.0], help="nm")
    ap.add_argument("--dose-min", type=float, default=30.0)
    ap.add_argument("--dose-max", type=float, default=2000.0)
    ap.add_argument("--noise-free-fraction", type=float, default=0.2)
    ap.add_argument("--no-augment", action="store_true", help="switch off random flips / transposes")
    ap.add_argument("--amp", choices=["auto", "on", "off"], default="auto", help="bfloat16 mixed precision (auto: on for CUDA)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=None, help="stop cleanly (and save) after this long, e.g. before a job's time limit")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/<run-name>_last.pt")
    ap.add_argument("--test-set", default=os.path.join(os.path.dirname(HERE), "ctf_test_set"),
                    help="folder with the 200-image test set; skipped if not found")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the best available)")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
    amp = (args.amp == "on") or (args.amp == "auto" and device.type == "cuda")
    os.makedirs(args.out, exist_ok=True)
    best_path, last_path = (os.path.join(args.out, f"{args.run_name}{s}") for s in (".pt", "_last.pt"))
    hist_path = os.path.join(args.out, f"{args.run_name}_history.csv")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    gen = CTFImageGenerator(args.exit_wave, device=device)
    pre = make_preprocessor(args.input, device)
    crop = INPUTS[args.input]["crop"]
    model = Scaled(build_model(args.arch, crop), device).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device {device} | {args.arch}, {n_params / 1e6:.1f} M parameters | input {args.input} ({crop}×{crop}) | "
          f"batch {args.batch} | {args.steps} steps | mixed precision {'on' if amp else 'off'}", flush=True)

    # fixed validation set, regenerated from a seed; check it really comes out identical twice
    X_val, y_val, val_doses = make_validation(gen, pre, args.val_size, args, device, seed=12345)
    X_chk, _, _ = make_validation(gen, pre, min(256, args.val_size), args, device, seed=12345)
    diff = (X_chk - X_val[:len(X_chk)]).abs().max().item()
    print(f"validation set: {len(X_val)} images, regenerated from its seed (repeat difference {diff:.1e})", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    g_train = torch.Generator(device=device); g_train.manual_seed(args.seed + 1)
    step, best, history = 0, -1.0, []
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.net.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
        g_train.set_state(ck["generator"].to("cpu") if device.type != "cpu" else ck["generator"])
        step, best, history = ck["step"], ck["best"], ck["history"]
        print(f"resumed at step {step} (best validation score {best:.1f})", flush=True)

    config = {**vars(args), "params_M": round(n_params / 1e6, 2), "offset": OFFSET, "scale": SCALE}
    tol = torch.tensor((5.0, 3.0, 3.0), device=device)
    huber = nn.HuberLoss(delta=1.0)
    t_start, t_block, losses, seen_block = time.time(), time.time(), [], 0
    while step < args.steps:
        model.train()
        img, lab = gen.random_batch(args.batch, tuple(args.defocus_range), tuple(args.astig_range), generator=g_train)
        y = to_vector(lab)
        if not args.no_augment:
            img, y = augment(img, y, g_train)
        x = pre(add_noise(img, random_doses(args.batch, args, device, g_train), generator=g_train))
        if device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            pred = model(x)
        loss = huber(pred / tol, y / tol)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step(); scheduler.step()
        losses.append(loss.item()); step += 1; seen_block += args.batch

        out_of_time = args.max_hours and (time.time() - t_start) / 3600 > args.max_hours
        if step % args.val_every == 0 or step == args.steps or out_of_time:
            score, by_dose = report(predict(model, X_val), y_val, val_doses)
            rate = seen_block / (time.time() - t_block)
            history.append({"step": step, "images_seen": step * args.batch, "train_loss": float(np.mean(losses)),
                            "val_score": float(score), **{f"val_{d}": float(v) for d, v in by_dose.items()},
                            "lr": scheduler.get_last_lr()[0], "images_per_s": rate, "minutes": (time.time() - t_start) / 60})
            with open(hist_path, "w", newline="") as f:
                w = csv.DictWriter(f, list(history[-1])); w.writeheader(); w.writerows(history)
            saved = ""
            if score > best:
                best = float(score)
                torch.save({"model": model.net.state_dict(), "config": config, "offset": torch.tensor(OFFSET), "scale": torch.tensor(SCALE),
                            "step": step, "val_score": best}, best_path)
                saved = "  saved"
            torch.save({"model": model.net.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "generator": g_train.get_state(), "step": step, "best": best, "history": history, "config": config}, last_path)
            print(f"step {step:6d}  loss {np.mean(losses):.3f}  validation {score:5.1f}  ("
                  + ", ".join(f"{d}: {v:.1f}" for d, v in by_dose.items())
                  + f")  {rate:,.0f} images/s  {(time.time() - t_start) / 60:.1f} min{saved}", flush=True)
            losses, seen_block, t_block = [], 0, time.time()
        if out_of_time:
            print(f"stopping: --max-hours {args.max_hours} reached; continue later with --resume", flush=True)
            break

    # final: the best model on the 200-image test set, if it is here
    if os.path.exists(os.path.join(args.test_set, "TRUTH.csv")):
        ck = torch.load(best_path, map_location=device, weights_only=True)
        model.net.load_state_dict(ck["model"])
        imgs, y_test, test_doses, names = load_test_set(args.test_set)
        X = torch.cat([pre(torch.tensor(imgs[s:s + 64], device=device)) for s in range(0, len(imgs), 64)])
        pred = predict(model, X)
        score, by_dose = report(pred, y_test, test_doses)
        print(f"TEST SET (best model, step {ck['step']}): {score:.1f}  (" + ", ".join(f"{d}: {v:.1f}" for d, v in by_dose.items())
              + ")   TEM-view's reference fitter: 88.4", flush=True)
        df_, a1_, th_ = to_optics(pred)
        with open(os.path.join(args.out, f"{args.run_name}_test_predictions.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg"])
            w.writerows(zip(names, df_.round(2), a1_.round(2), th_.round(2)))
    else:
        print("test set not found (pass --test-set to score on the 200 test images)")


if __name__ == "__main__":
    main()
