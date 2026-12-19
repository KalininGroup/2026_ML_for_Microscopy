import json
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from holo_challenge.core import reconstruct, sideband_wave, measurement

# --- settings ---
ROOT = "data/public"                 # made by: python -m holo_challenge.download
OUT = "results/public"
CARRIER = (-73, 14)                  # the starter's detected sideband for this release
RADIUS = 12                          # the starter's aperture for 512 x 512 images
EMPTY = (14, 73)                     # same spatial frequency, rotated 90 degrees: no fringes there
HIGHPASS_SIGMA = 8                   # removes smooth vacuum structure before comparing noise
BORDER = 32
BOOT = 8
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)

# --- per vacuum pair: observed phase noise vs Poisson model vs measured-noise-floor model ---
man = json.load(open(ROOT + "/manifest.json"))
rows = []
for p in sorted(man["pairs"], key=lambda q: (q["group"], q["exposure_label"])):
    obj = np.asarray(Image.open(os.path.join(ROOT, p["object"])), dtype=float)
    ref = np.asarray(Image.open(os.path.join(ROOT, p["reference"])), dtype=float)
    rec = reconstruct(obj, ref, carrier=CARRIER, radius=RADIUS)
    res = rec.phase - gaussian_filter(rec.phase, HIGHPASS_SIGMA)
    observed = float(res[BORDER:-BORDER, BORDER:-BORDER].std())
    ow, _ = sideband_wave(obj, CARRIER, RADIUS)
    rw, _ = sideband_wave(ref, CARRIER, RADIUS)
    nw, _ = sideband_wave(obj, EMPTY, RADIUS)
    unit, _ = sideband_wave(rng.normal(0, np.sqrt(obj.mean()), obj.shape) + 1e5, EMPTY, RADIUS)
    gain = float(np.mean(np.abs(nw)**2) / np.mean(np.abs(unit)**2))
    pred = {}
    for name, g in [("poisson", 1.0), ("measured_floor", gain)]:
        vals = []
        for k in range(BOOT):
            a, _ = sideband_wave(rng.normal(0, np.sqrt(obj.mean() * g), obj.shape) + 1e5, CARRIER, RADIUS)
            b, _ = sideband_wave(rng.normal(0, np.sqrt(ref.mean() * g), obj.shape) + 1e5, CARRIER, RADIUS)
            ph = np.unwrap(np.unwrap(np.angle((ow + a) * np.conj(rw + b)), axis=0), axis=1)
            r2 = ph - gaussian_filter(ph, HIGHPASS_SIGMA)
            vals.append(r2[BORDER:-BORDER, BORDER:-BORDER].std())
        pred[name] = float(np.mean(vals) / np.sqrt(2))   # bootstrap adds noise on top of noise
    rows.append(dict(group=p["group"], exposure=p["exposure_label"], mean_value=float(obj.mean()),
                     visibility=rec.visibility, noise_gain=gain, observed_rad=observed,
                     poisson_rad=pred["poisson"], measured_floor_rad=pred["measured_floor"],
                     vacuum_measurement_rad=measurement(rec.phase)))
    r = rows[-1]
    print("%-16s exp %4.1f  observed %.4f | Poisson model %.4f (x%.2f) | measured floor %.4f (x%.2f) | gain %.1f" % (
        r["group"], r["exposure"], observed, r["poisson_rad"], observed / r["poisson_rad"],
        r["measured_floor_rad"], observed / r["measured_floor_rad"], gain))
json.dump(rows, open(OUT + "/noise_model_check.json", "w"), indent=1)
print("saved", OUT)
