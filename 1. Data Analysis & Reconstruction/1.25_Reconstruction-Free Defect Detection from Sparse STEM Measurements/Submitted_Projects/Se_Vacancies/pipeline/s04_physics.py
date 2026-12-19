import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

# --- settings ---
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "wse2"
OUT = ROOT / "work" / "physics"
IMAGE_IDS = list(range(1, 108))
A_WSE2 = 3.282          # in-plane lattice constant, Angstrom (2H-WSe2)
D100 = A_WSE2 * np.sqrt(3) / 2
Z_W = 74
Z_SE = 34
Z_EXP = 1.7             # HAADF intensity ~ Z^1.7 per atom (column sum)
FREQ_MIN = 0.035
FREQ_MAX = 0.25
FREQ_PAIRS = 6
PEAK_SEP = 6
BG_SIGMA = 24
SMOOTH = 1.0
BORDER = 12
SITE_RADIUS = 3.0
PRED_FILE = ROOT / "work" / "results" / "test_predictions.npz"
PRED_KEY = "block_k13__direct_learned__%d"
MATCH_R = 5.0
VACANCY_CUT = 0.75

OUT.mkdir(parents=True, exist_ok=True)
H = W = 1024
yy, xx = np.mgrid[:H, :W]
fy, fx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
fr = np.hypot(fy, fx)
allowed = (fr >= FREQ_MIN) & (fr <= FREQ_MAX) & ((fy > 0) | ((fy == 0) & (fx > 0)))
ar = np.arange(H)
rows = []
intact_ratio = []
fp_rows = []
preds = dict(np.load(PRED_FILE)) if PRED_FILE.exists() else {}
for image_id in IMAGE_IDS:
    image = np.asarray(Image.open(DATA / "image" / ("%d.png" % image_id)), float) / 255
    rgb = np.asarray(Image.open(DATA / "label" / ("%d.png" % image_id)).convert("RGB"))
    boxes = np.loadtxt(DATA / "bbox" / ("%d.txt" % image_id), ndmin=2)
    gt = np.column_stack((boxes[:, 2] * H - .5, boxes[:, 1] * W - .5))

    # --- lattice frequencies from the full frame -> pixel size ---
    spec = np.abs(np.fft.fft2(image - image.mean()))
    spec[~allowed] = 0
    freqs = []
    for k in range(FREQ_PAIRS):
        py, px = np.unravel_index(np.argmax(spec), spec.shape)
        freqs.append([fy[py, px], fx[py, px], spec[py, px]])
        dy = np.minimum(np.abs(ar - py), H - np.abs(ar - py))
        dx = np.minimum(np.abs(ar - px), W - np.abs(ar - px))
        spec[(dy[:, None] ** 2 + dx[None, :] ** 2) <= PEAK_SEP ** 2] = 0
    freqs = np.array(freqs)
    qmag = np.hypot(freqs[:, 0], freqs[:, 1])
    q_first = np.sort(qmag)[:3]
    q100 = float(np.median(q_first))
    pixel_pm = 100 * D100 * q100

    # --- perfect-lattice background from all pixels (reference only) ---
    dc = gaussian_filter(image, BG_SIGMA)
    background = dc.copy()
    for qy, qx, s in freqs:
        carrier = np.exp(2j * np.pi * (qy * yy + qx * xx))
        amp = gaussian_filter((image - dc) * carrier.conj(), BG_SIGMA)
        background += 2 * np.real(amp * carrier)
    cell = int(round(1 / q100))
    floor = minimum_filter(background, size=cell)

    # --- lattice sites and the two sublattices (bright W, dimmer Se2) ---
    sites = background == maximum_filter(background, size=max(3, int(0.6 / q100 / np.sqrt(3))))
    sites &= background - dc > 0.02
    sites[:BORDER] = False
    sites[-BORDER:] = False
    sites[:, :BORDER] = False
    sites[:, -BORDER:] = False
    site_yx = np.argwhere(sites)
    bg_site = background[sites] - floor[sites]
    lo = np.percentile(bg_site, 25)
    hi = np.percentile(bg_site, 75)
    for it in range(30):
        cut = (lo + hi) / 2
        lo = bg_site[bg_site < cut].mean()
        hi = bg_site[bg_site >= cut].mean()
    is_w = bg_site >= cut
    smooth = gaussian_filter(image, SMOOTH)
    obs_site = smooth[sites] - floor[sites]
    w_level = np.median(obs_site[is_w])
    se_level = np.median(obs_site[~is_w])

    # --- assign each labelled defect to its nearest lattice site ---
    d = np.hypot(gt[:, None, 0] - site_yx[None, :, 0], gt[:, None, 1] - site_yx[None, :, 1])
    near = d.argmin(axis=1)
    defect_site = np.zeros(len(site_yx), bool)
    for i in range(len(boxes)):
        b = boxes[i]
        n = near[i]
        y0 = int(max((b[2] - b[4] / 2) * H, 0))
        y1 = int(min((b[2] + b[4] / 2) * H + 1, H))
        x0 = int(max((b[1] - b[3] / 2) * W, 0))
        x1 = int(min((b[1] + b[3] / 2) * W + 1, W))
        patch = rgb[y0:y1, x0:x1].reshape(-1, 3)
        blue = bool(np.any((patch[:, 2] > 128) & (patch[:, 1] < 128)))
        green = bool(np.any((patch[:, 1] > 128) & (patch[:, 2] < 128)))
        cls = "mixed" if (blue and green) else "green" if green else "blue"
        dist = float(d[i, n])
        defect_site[n] = True
        rows.append(dict(image=image_id, cls=cls, dist_px=dist,
                         sublattice="W" if is_w[n] else "Se2",
                         ratio_to_intact_se2=float(obs_site[n] / se_level),
                         ratio_to_intact_w=float(obs_site[n] / w_level),
                         pixel_pm=pixel_pm))
    # --- false alarms of the held-out detector: what does the full frame show there? ---
    intact_se = obs_site[(~is_w) & (~defect_site)] / se_level
    key = PRED_KEY % image_id
    if key in preds and len(preds[key]):
        p = preds[key].astype(float)
        dp = np.hypot(p[:, None, 0] - gt[None, :, 0], p[:, None, 1] - gt[None, :, 1]).min(axis=1)
        for yx in p[dp > MATCH_R]:
            ds = np.hypot(site_yx[:, 0] - yx[0], site_yx[:, 1] - yx[1])
            n = int(ds.argmin())
            fp_rows.append(dict(image=image_id, sublattice="W" if is_w[n] else "Se2",
                                ratio_to_intact_se2=float(obs_site[n] / se_level),
                                intact_below_cut=float(np.mean(intact_se < VACANCY_CUT))))
    intact_ratio.append(dict(image=image_id, pixel_pm=pixel_pm, cell_px=1 / q100,
                             se2_over_w=float(se_level / w_level),
                             n_sites=int(len(site_yx)), n_w=int(is_w.sum())))
    print(image_id, "px=%.2f pm" % pixel_pm, "Se2/W=%.3f" % (se_level / w_level), len(gt), flush=True)

(OUT / "defect_sites.json").write_text(json.dumps(rows))
(OUT / "frames.json").write_text(json.dumps(intact_ratio))
(OUT / "false_alarms.json").write_text(json.dumps(fp_rows))
if fp_rows:
    fr_ = np.array([r["ratio_to_intact_se2"] for r in fp_rows])
    on_se = np.array([r["sublattice"] == "Se2" for r in fp_rows])
    base = np.mean([r["intact_below_cut"] for r in fp_rows])
    print("held-out false alarms: n=%d, on Se2 %.2f, dark (<%.2f x intact Se2) %.2f; intact Se2 sites that dark: %.3f" % (
        len(fp_rows), on_se.mean(), VACANCY_CUT, np.mean(on_se & (fr_ < VACANCY_CUT)), base))
pred = 2 * Z_SE ** Z_EXP / Z_W ** Z_EXP
ratios = np.array([r["se2_over_w"] for r in intact_ratio])
pix = np.array([r["pixel_pm"] for r in intact_ratio])
print("pixel size pm: median %.2f, range %.2f-%.2f" % (np.median(pix), pix.min(), pix.max()))
print("intact Se2/W measured median %.3f (IQR %.3f-%.3f); Z^%.1f predicts %.3f" % (
    np.median(ratios), np.percentile(ratios, 25), np.percentile(ratios, 75), Z_EXP, pred))
for cls in ["blue", "green", "mixed"]:
    sel = [r for r in rows if r["cls"] == cls and r["dist_px"] <= SITE_RADIUS]
    if not sel:
        continue
    se = [r for r in sel if r["sublattice"] == "Se2"]
    rr = np.array([r["ratio_to_intact_se2"] for r in se])
    print(cls, "n=%d on-site, Se2 fraction %.2f, I/I(Se2) median %.2f IQR %.2f-%.2f" % (
        len(sel), len(se) / len(sel), np.median(rr), np.percentile(rr, 25), np.percentile(rr, 75)))
