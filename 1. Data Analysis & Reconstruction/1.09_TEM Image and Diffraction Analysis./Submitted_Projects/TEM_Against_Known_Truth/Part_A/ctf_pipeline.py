"""CNN + physics pipeline for Part A: the CNN gives a first guess, the physics fit refines it.

    import ctf_pipeline as cp
    cnn = cp.load_cnn("HPC/models/resnet18_full.pt")        # a model saved by HPC/train_ctf_cnn.py or notebook 1
    guesses = cp.cnn_predict(cnn, images)                   # (N, 3): defocus_nm, astigmatism_nm, astigmatism_deg
    spec = cp.Spectrum(image, pixel_A=0.8929, kV=200, Cs_mm=1.2)
    fit = cp.refine(spec, guesses[0])                       # dict: defocus_nm, astigmatism_nm, astigmatism_deg, fit_quality

The physics part is the reference fitter (TEM-view js/calibrate.js, fitCTF) with its own search for a starting point
(the 1D defocus scan and the wedge fit) replaced by a starting point we supply. What is kept, unchanged:
  * the power spectrum: four 128-px Hann-windowed tiles, summed;
  * the flattening: log, minus a ±5 px moving average of the rotational average, ring band 4–54 px;
  * the model −cos 2χ and the match score (a correlation; reported as fit_quality);
  * the pattern search that refines defocus and both astigmatism components together.
One optional addition: `phase` (radians) adds amplitude contrast to the model, −cos 2(χ + phase). phase = 0 is the
reference fitter's model.

numpy only, except load_cnn / cnn_predict, which need PyTorch and the HPC folder.
"""
import os
import sys

import numpy as np

PART_A = os.path.dirname(os.path.abspath(__file__))     # this folder (Part_A/), which holds HPC/


# ============================================================================== the physics
def wavelength_A(kV):
    """Relativistic electron wavelength in Å."""
    V = kV * 1e3
    return 12.2643 / np.sqrt(V * (1 + 0.978476e-6 * V))


def normalize(a):
    a = np.asarray(a, float) - np.mean(a)
    return a / (np.sqrt(np.mean(a ** 2)) or 1.0)


class Spectrum:
    """The flattened power spectrum of one image, ready to compare with the CTF model (reference fitter stages 1–2)."""

    def __init__(self, img, pixel_A, kV=200.0, Cs_mm=1.2):
        img = np.asarray(img, float)
        h, w = img.shape
        B = min(512, 2 ** int(np.floor(np.log2(min(w, h)))))          # 128 for a 224-px image
        step = B // 2
        positions = [(x, y) for y in range(0, h - B + 1, step) for x in range(0, w - B + 1, step)]
        i = np.arange(B)
        win1 = 0.5 - 0.5 * np.cos(2 * np.pi * (i + 0.5) / B)
        window = np.outer(win1, win1)
        PS = 0
        for x0, y0 in positions:
            t = img[y0:y0 + B, x0:x0 + B]
            PS = PS + np.fft.fftshift(np.abs(np.fft.fft2((t - t.mean()) * window)) ** 2)

        c0, dk = B // 2, 1 / (B * pixel_A)
        L = np.log(PS + 1e-30)
        yy, xx = np.indices((B, B))
        r = np.hypot(xx - c0, yy - c0)
        r_int = np.floor(r + 0.5).astype(int)
        R = c0
        prof = np.array([L[r_int == q].mean() for q in range(R + 1)])
        hw = max(3, int(np.floor(B / 28 + 0.5)))
        bg = np.array([prof[max(1, q - hw):min(R, q + hw) + 1].mean() for q in range(R + 1)])
        rmin, rmax = max(4, int(np.floor(B / 40 + 0.5))), int(np.floor(0.85 * c0 + 0.5))
        use = (r >= rmin) & (r <= rmax)
        rr = r[use]
        r0 = np.minimum(R - 1, np.floor(rr)).astype(int)
        f = rr - r0
        kx, ky = (xx[use] - c0) * dk, (yy[use] - c0) * dk

        self.data = normalize(L[use] - (bg[r0] * (1 - f) + bg[r0 + 1] * f))
        lam, Cs = wavelength_A(kV), Cs_mm * 1e7
        k2, theta = kx ** 2 + ky ** 2, np.arctan2(ky, kx)
        # χ = π λ k² (Δf + a1x cos2θ + a1y sin2θ) + ½ π Cs λ³ k⁴, with a1x = A1 cos 2θ_A and a1y = A1 sin 2θ_A
        self._a = np.pi * lam * k2
        self._cos2, self._sin2 = np.cos(2 * theta), np.sin(2 * theta)
        self._cs = 0.5 * np.pi * Cs * lam ** 3 * k2 ** 2
        self.n = len(self.data)

    def model(self, df_A, a1x_A, a1y_A, phase=0.0):
        chi = self._a * (df_A + a1x_A * self._cos2 + a1y_A * self._sin2) + self._cs
        return -np.cos(2 * (chi + phase))

    def score(self, df_A, a1x_A, a1y_A, phase=0.0):
        """The reference fitter's match score (calibrate.js line 110): a correlation, up to 1."""
        m = self.model(df_A, a1x_A, a1y_A, phase)
        return (self.data * m).sum() / np.sqrt(max(1e-12, (m ** 2).sum() - m.sum() ** 2 / self.n) * self.n)


def to_xy(astigmatism, angle_deg):
    t = np.radians(2 * np.asarray(angle_deg, float))
    return astigmatism * np.cos(t), astigmatism * np.sin(t)


def from_xy(a1x, a1y):
    return np.hypot(a1x, a1y), (np.degrees(np.arctan2(a1y, a1x)) / 2) % 180


def refine(spec, start, phase=0.0, step_nm=2.0, min_step_nm=0.05, max_rounds=200):
    """Refine (defocus, astigmatism, angle) from `start` by the reference fitter's pattern search.

    start -- (defocus_nm, astigmatism_nm, astigmatism_deg), e.g. the CNN's guess.
    Each round tries ± one step on defocus and on both astigmatism components, keeps any change that improves the
    match score, and halves the step when nothing improves. The reference starts with a step of 0.04·|defocus| + 2 nm
    (it begins further away); 2 nm suits a CNN guess that is usually within a nanometre or two. Both stop at 0.05 nm.
    Returns a dict with the refined values, fit_quality (the final match score) and how many scores were evaluated."""
    df, a1, ang = (float(v) for v in start)
    p = [10 * df, *(10 * v for v in to_xy(a1, ang))]                   # Å
    f = spec.score(*p, phase)
    st, evals = 10 * step_nm, 1
    for _ in range(max_rounds):
        if st <= 10 * min_step_nm:
            break
        moved = False
        for d in range(3):
            for sg in (1, -1):
                trial = list(p)
                trial[d] += sg * st
                g = spec.score(*trial, phase)
                evals += 1
                if g > f:
                    f, p, moved = g, trial, True
        if not moved:
            st /= 2
    A1, A1a = from_xy(p[1], p[2])
    return {"defocus_nm": p[0] / 10, "astigmatism_nm": A1 / 10, "astigmatism_deg": A1a,
            "fit_quality": f, "evaluations": evals}


# ============================================================================== the CNN
def _hpc():
    folder = os.path.join(PART_A, "HPC")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import train_ctf_cnn
    return train_ctf_cnn


def default_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_cnn(path, device=None):
    """Load a model saved by HPC/train_ctf_cnn.py (any --arch / --input) or by Part_A_1_local_CNN.ipynb (small, tiles).
    Returns a dict with the model, its preprocessing, the device and a short description."""
    import torch
    tc = _hpc()
    device = device or default_device()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    config = ck.get("config", {}) or {}
    arch, kind = config.get("arch", "small"), config.get("input", "tiles")   # notebook 1 checkpoints: small, tiles
    net = tc.build_model(arch, tc.INPUTS[kind]["crop"])
    net.load_state_dict(ck["model"])
    model = tc.Scaled(net.to(device), device)
    model.offset = torch.as_tensor(ck.get("offset", tc.OFFSET), dtype=torch.float32, device=device)
    model.scale = torch.as_tensor(ck.get("scale", tc.SCALE), dtype=torch.float32, device=device)
    model.eval()
    params = sum(p.numel() for p in net.parameters()) / 1e6
    seen = ck.get("step", ck.get("epoch", "?"))
    return {"model": model, "pre": tc.make_preprocessor(kind, device), "device": device,
            "name": os.path.splitext(os.path.basename(path))[0],
            "description": f"{arch} / {kind}, {params:.1f} M parameters, validation score {ck.get('val_score', float('nan')):.1f}"
                           f" (saved at step/epoch {seen})"}


def cnn_predict(cnn, images, batch=64):
    """images: (N, 224, 224) array -> (N, 3) array of defocus_nm, astigmatism_nm, astigmatism_deg."""
    import torch
    tc = _hpc()
    out = []
    with torch.no_grad():
        for s in range(0, len(images), batch):
            x = torch.tensor(np.asarray(images[s:s + batch], np.float32), device=cnn["device"])
            out.append(cnn["model"](cnn["pre"](x)).float().cpu().numpy())
    d, a, t = tc.to_optics(np.concatenate(out))
    return np.stack([d, a, t], 1)


def simulated_guesses(truth, seed=0, defocus_sd=1.5, astig_sd=1.0, outlier_fraction=0.03, outlier_nm=10.0):
    """Stand-in for a CNN while no trained model is available: the true values plus random errors of about the
    size the first small CNN made (spread 1.5 nm in defocus, 1 nm in each astigmatism component), and a few
    larger defocus errors. truth: (N, 3) defocus_nm, astigmatism_nm, astigmatism_deg."""
    rng = np.random.default_rng(seed)
    truth = np.asarray(truth, float)
    n = len(truth)
    ax, ay = to_xy(truth[:, 1], truth[:, 2])
    df = truth[:, 0] + rng.normal(0, defocus_sd, n)
    out = rng.random(n) < outlier_fraction
    df[out] += rng.choice([-1, 1], out.sum()) * outlier_nm
    a, t = from_xy(ax + rng.normal(0, astig_sd, n), ay + rng.normal(0, astig_sd, n))
    return np.stack([df, a, t], 1)
