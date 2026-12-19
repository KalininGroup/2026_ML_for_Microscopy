import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation
import temview_kit as tk

# --- settings ---
SEED = 1
AP = 0.045                 # aperture (rad), from the task target
W = 256                    # Ronchigram size (px)
TH_D = AP * 1.08           # half-width of the displayed pattern (rad)
PATCH = 24                 # px
GRID = 16                  # px between patch centres
R_MAX = 0.9                # fraction of the aperture used
D_C1 = 2.0                # nm defocus perturbation
D_A1 = 2.0                # nm stigmator perturbation
RAD_PX = 2 * TH_D / W

# --- microscope and hidden truth (dev only) ---
tem = tk.connect()
tem.set(kV=200)
tem.challenge("corrector-ronch", seed=SEED)
truth = tem.reveal()["hidden"]["mis"]
print("mis", truth)
# known total = knob + mis: put the knobs at -mis + TEST
TEST = {"df": -40.0, "C3": 0.0, "A1": [0.0, 0.0], "B2": [0.0, 0.0], "A2": [0.0, 0.0], "A3": [0.0, 0.0]}
K = {k: (np.array(TEST[k]) - np.array(truth[k])) for k in TEST}
def_nm = float(K["df"])
tem.set(defocus_nm=def_nm)
ab = {}
for k, n in (("A1", 2), ("B2", 1), ("A2", 3), ("A3", 4)):
    v = K[k]
    ab[k] = (float(np.hypot(*v)), float(np.degrees(np.arctan2(v[1], v[0])) / n % (360 / n)))
tem.aberrations(Cs_um=float(K["C3"]), **ab)
print("expected (A):", "C1", TEST["df"] * 10, "A1", np.array(TEST["A1"]) * 10, "B2", np.array(TEST["B2"]) * 10,
      "A2", np.array(TEST["A2"]) * 10, "C3", TEST["C3"] * 1e4, "A3", np.array(TEST["A3"]) * 1e4)
print(tem.score())

# --- three Ronchigrams: base, defocus step, stigmator step ---
imgs = []
imgs.append(tem.acquire().arrays["pattern"].astype(float))
tem.set(defocus_nm=def_nm + D_C1)
imgs.append(tem.acquire().arrays["pattern"].astype(float))
tem.set(defocus_nm=def_nm)
v = K["A1"] + np.array([D_A1, 0.0])
tem.aberrations(A1=(float(np.hypot(*v)), float(np.degrees(np.arctan2(v[1], v[0])) / 2 % 180)))
imgs.append(tem.acquire().arrays["pattern"].astype(float))
np.save("/tmp/ronch_seed%d.npy" % SEED, np.array(imgs))

# --- local displacements ---
c = (np.arange(W) + 0.5) / W * 2 - 1
win = np.outer(np.hanning(PATCH), np.hanning(PATCH))
rows = []
for cy in range(PATCH // 2, W - PATCH // 2, GRID):
    for cx in range(PATCH // 2, W - PATCH // 2, GRID):
        tx = ((cx + 0.5) / W * 2 - 1) * TH_D
        ty = ((cy + 0.5) / W * 2 - 1) * TH_D
        if np.hypot(tx, ty) > R_MAX * AP:
            continue
        sl = (slice(cy - PATCH // 2, cy + PATCH // 2), slice(cx - PATCH // 2, cx + PATCH // 2))
        ref = imgs[0][sl]
        ref = (ref - ref.mean()) * win
        us = []
        for k in (1, 2):
            tot = np.zeros(2)
            for it in range(4):
                big = imgs[k][cy - PATCH:cy + PATCH, cx - PATCH:cx + PATCH]
                if big.shape != (2 * PATCH, 2 * PATCH):
                    break
                sh = ndi.shift(big, tot, order=3, mode="nearest")
                mov = sh[PATCH // 2:PATCH // 2 + PATCH, PATCH // 2:PATCH // 2 + PATCH]
                mov = (mov - mov.mean()) * win
                s, err, _ = phase_cross_correlation(ref, mov, upsample_factor=20, normalization=None)
                tot = tot + s
                if np.hypot(*s) < 0.05:
                    break
            us.append((-tot[1] * RAD_PX, -tot[0] * RAD_PX, err))
        rows.append((tx, ty, us))
print("patches", len(rows))

# --- linear fit: H(theta) u = delta * grad P ---
names = ["C1", "A1x", "A1y", "B2x", "B2y", "A2x", "A2y", "C3", "A3x", "A3y"]
A = []
b = []
for tx, ty, us in rows:
    x = tx
    y = ty
    Hs = [np.array([[1, 0], [0, 1]]), np.array([[1, 0], [0, -1]]), np.array([[0, 1], [1, 0]]),
          np.array([[6 * x, 2 * y], [2 * y, 2 * x]]), np.array([[2 * y, 2 * x], [2 * x, 6 * y]]),
          np.array([[2 * x, -2 * y], [-2 * y, -2 * x]]), np.array([[2 * y, 2 * x], [2 * x, -2 * y]]),
          np.array([[3 * x * x + y * y, 2 * x * y], [2 * x * y, x * x + 3 * y * y]]),
          np.array([[3 * x * x - 3 * y * y, -6 * x * y], [-6 * x * y, 3 * y * y - 3 * x * x]]),
          np.array([[6 * x * y, 3 * x * x - 3 * y * y], [3 * x * x - 3 * y * y, -6 * x * y]])]
    grads = [np.array([x, y]) * D_C1 * 10, np.array([x, -y]) * D_A1 * 10]
    for j in range(2):
        u = np.array(us[j][:2])
        cols = np.array([h @ u for h in Hs]).T          # 2 x 10
        A.append(cols[0])
        A.append(cols[1])
        b.append(grads[j][0])
        b.append(grads[j][1])
A = np.array(A)
b = np.array(b)
coef = np.linalg.lstsq(A, b, rcond=None)[0]
for sgn in (1, -1):
    print("sign", sgn)
    for n_, v in zip(names, sgn * coef):
        print("  %4s %12.2f A" % (n_, v))

# --- check the displacement field for a pure defocus ---
pred = []
meas = []
for tx, ty, us in rows:
    pred.append(np.array([tx, ty]) * D_C1 * 10 / (TEST["df"] * 10))
    meas.append(us[0][:2])
pred = np.array(pred)
meas = np.array(meas)
print("pred vs meas (first 8):")
for p, m in list(zip(pred, meas))[::17]:
    print(np.round(p * 1e3, 2), np.round(m * 1e3, 2))
print("ratio fit:", np.sum(pred * meas) / np.sum(pred * pred))
r = np.hypot(*(pred.T)) / (D_C1 / abs(TEST["df"]))
for lo, hi in [(0, 0.01), (0.01, 0.02), (0.02, 0.03), (0.03, 0.045)]:
    m = (r >= lo) & (r < hi)
    print("theta %.3f-%.3f ratio %.3f n %d" % (lo, hi, np.sum(pred[m] * meas[m]) / np.sum(pred[m] ** 2), m.sum()))
