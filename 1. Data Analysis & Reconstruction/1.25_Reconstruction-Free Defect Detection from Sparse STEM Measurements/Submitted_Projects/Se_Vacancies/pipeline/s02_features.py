import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from scipy.ndimage import convolve, gaussian_filter, maximum_filter

# --- settings ---
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "wse2"
MASKS = ROOT / "work" / "masks"
OUT = ROOT / "work" / "features"
IMAGE_IDS = list(range(1, 108))
SHARD = int(sys.argv[1]) if len(sys.argv) > 1 else 0
NSHARDS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
FREQ_MIN = 0.035
FREQ_MAX = 0.25
FREQ_PAIRS = 6
PEAK_SEP = 6
BG_SIGMA = 24
SCALES = [1.0, 1.5, 2.0, 3.0]
GATE_SIGMA = 0.7
GATE_WINDOW = 7
GATE_CONTRAST = 0.04
BORDER = 12
MIN_EFFECTIVE = 2
HARM_ITERS = 250
HARM_TOL = 1e-5
LABEL_RADIUS = 5.0

# --- shared grids ---
OUT.mkdir(parents=True, exist_ok=True)
mask_names = [r["name"] for r in json.loads((MASKS / "masks.json").read_text())]
H = W = 1024
yy, xx = np.mgrid[:H, :W]
fy, fx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
fr = np.hypot(fy, fx)
allowed = (fr >= FREQ_MIN) & (fr <= FREQ_MAX) & ((fy > 0) | ((fy == 0) & (fx > 0)))
ar = np.arange(H)
cross = np.array([[0, .25, 0], [.25, 0, .25], [0, .25, 0]])

for image_id in IMAGE_IDS[SHARD::NSHARDS]:
    target = OUT / ("img%03d.npz" % image_id)
    if target.exists():
        continue
    # --- load image, labels (labels only used to tag candidates, never as features) ---
    image = np.asarray(Image.open(DATA / "image" / ("%d.png" % image_id)), float) / 255
    if image.ndim == 3:
        image = image[..., 0]
    rgb = np.asarray(Image.open(DATA / "label" / ("%d.png" % image_id)).convert("RGB"))
    boxes = np.loadtxt(DATA / "bbox" / ("%d.txt" % image_id), ndmin=2)
    gt = np.column_stack((boxes[:, 2] * H - .5, boxes[:, 1] * W - .5))
    gt_class = []
    for b in boxes:
        y0 = int(max((b[2] - b[4] / 2) * H, 0))
        y1 = int(min((b[2] + b[4] / 2) * H + 1, H))
        x0 = int(max((b[1] - b[3] / 2) * W, 0))
        x1 = int(min((b[1] + b[3] / 2) * W + 1, W))
        patch = rgb[y0:y1, x0:x1].reshape(-1, 3)
        has_blue = bool(np.any((patch[:, 2] > 128) & (patch[:, 1] < 128)))
        has_green = bool(np.any((patch[:, 1] > 128) & (patch[:, 2] < 128)))
        gt_class.append(2 if (has_blue and has_green) else 1 if has_green else 0)
    store = dict(gt=gt, gt_class=np.array(gt_class))

    for name in mask_names:
        mask_bool = np.load(MASKS / (name + ".npy"))
        mask = mask_bool.astype(float)
        idx = np.flatnonzero(mask_bool)
        values = image.ravel()[idx]
        observed = np.zeros((H, W))
        observed.ravel()[idx] = values
        t0 = perf_counter()

        # --- periodic background fitted to measured pixels only ---
        spec = np.abs(np.fft.fft2(observed - values.mean() * mask))
        spec[~allowed] = 0
        freqs = []
        for k in range(FREQ_PAIRS):
            py, px = np.unravel_index(np.argmax(spec), spec.shape)
            freqs.append([fy[py, px], fx[py, px]])
            dy = np.minimum(np.abs(ar - py), H - np.abs(ar - py))
            dx = np.minimum(np.abs(ar - px), W - np.abs(ar - px))
            spec[(dy[:, None] ** 2 + dx[None, :] ** 2) <= PEAK_SEP ** 2] = 0
        density = np.maximum(gaussian_filter(mask, BG_SIGMA), 1e-12)
        dc = gaussian_filter(observed, BG_SIGMA) / density
        background = dc.copy()
        for qy, qx in freqs:
            carrier = np.exp(2j * np.pi * (qy * yy + qx * xx))
            amp = gaussian_filter((observed - dc * mask) * carrier.conj(), BG_SIGMA) / density
            background += 2 * np.real(amp * carrier)
        residual = background.ravel()[idx] - values
        mad = np.median(np.abs(residual - np.median(residual)))
        noise = max(1.4826 * mad, 1 / 255)

        # --- candidate lattice sites from the background only ---
        gate = gaussian_filter(background, GATE_SIGMA)
        sites = (gate == maximum_filter(gate, size=GATE_WINDOW)) & (background - dc >= GATE_CONTRAST)
        sites[:BORDER] = False
        sites[-BORDER:] = False
        sites[:, :BORDER] = False
        sites[:, -BORDER:] = False
        cand = np.argwhere(sites)
        cy = cand[:, 0]
        cx = cand[:, 1]
        t_common = perf_counter() - t0

        # --- direct features: smoothed measured deficits at several scales ---
        t1 = perf_counter()
        sparse_res = np.zeros((H, W))
        sparse_res.ravel()[idx] = residual
        direct = []
        support = []
        for s in SCALES:
            wgt = gaussian_filter(mask, s, mode="constant")
            k1 = np.exp(-np.arange(-int(4 * s + .5), int(4 * s + .5) + 1) ** 2 / (2 * s * s))
            k1 /= k1.sum()
            wsq = gaussian_filter(mask, s / np.sqrt(2), mode="constant") * float(np.sum(k1 ** 2) ** 2)
            eff = wgt ** 2 / np.maximum(wsq, 1e-12)
            deficit = gaussian_filter(sparse_res, s, mode="constant") / np.maximum(wgt, 1e-12)
            score = deficit / (noise / np.sqrt(np.maximum(eff, 1e-12)))
            score[eff < MIN_EFFECTIVE] = 0
            direct.append(score[cy, cx])
            support.append(eff[cy, cx])
        t_direct = perf_counter() - t1

        # --- harmonic reconstruction, then the same features on the completed image ---
        t2 = perf_counter()
        comp = -gaussian_filter(sparse_res, 2.0, mode="constant") / np.maximum(gaussian_filter(mask, 2.0, mode="constant"), 1e-12)
        comp.ravel()[idx] = -residual
        buf = np.empty_like(comp)
        for it in range(HARM_ITERS):
            convolve(comp, cross, output=buf, mode="reflect")
            buf.ravel()[idx] = -residual
            change = np.max(np.abs(buf - comp)) if it % 10 == 0 else 1.0
            comp, buf = buf, comp
            if change < HARM_TOL:
                break
        recon = np.clip(background + comp, 0, 1)
        recon.ravel()[idx] = values
        harm = []
        for s in SCALES:
            score = gaussian_filter(background - recon, s) / noise
            harm.append(score[cy, cx])
        t_harm = perf_counter() - t2
        unknown = ~mask_bool
        rmse = float(np.sqrt(np.mean((recon[unknown] - image[unknown]) ** 2)))

        # --- context features shared by both families (background only) ---
        ctx = [background[cy, cx] - dc[cy, cx], dc[cy, cx], background[cy, cx]]

        # --- training tag: candidate within LABEL_RADIUS of a supplied center ---
        dist = np.hypot(cy[:, None] - gt[None, :, 0], cx[:, None] - gt[None, :, 1])
        positive = dist.min(axis=1) <= LABEL_RADIUS

        store[name + "__cand"] = cand.astype(np.int16)
        store[name + "__direct"] = np.column_stack(direct + support[2:3] + ctx).astype(np.float32)
        store[name + "__harm"] = np.column_stack(harm + support[2:3] + ctx).astype(np.float32)
        store[name + "__pos"] = positive
        store[name + "__time"] = np.array([t_common, t_direct, t_harm])
        store[name + "__rmse"] = np.array(rmse)
        store[name + "__freqs"] = np.array(freqs)
        print(image_id, name, len(cand), int(positive.sum()), len(gt),
              "t=%.1f/%.1f/%.1f" % (t_common, t_direct, t_harm), "rmse=%.4f" % rmse, flush=True)
    np.savez_compressed(target, **store)
