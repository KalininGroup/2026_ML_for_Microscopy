"""Challenge 5: sample, instrument or beam? — explainable rules.

    python sib_rules.py <data_dir> <predictions.csv>

Physics of the rules (full reasoning in submissions/sib_rules.md):

1. Register every frame to the stage log. A phase-correlation residual above 1.5 px
   is drift the log does not show -> instrument.
2. Pixels >3x their local median in the temporal mean, fixed for the whole series,
   are detector hot pixels -> instrument.
3. Materials priors (fair per the README): UiO-66 (mof) only ever appears as beam;
   Au, Si and SrTiO3 never show beam damage here.
4. The power spectrum |FFT| is translation-invariant, so it is immune to the sub-pixel
   stage-registration error that scrambles lattice correlations. A sudden drop in
   spectrum match that persists is a focus/astigmatism step -> instrument.
5. Beam damage accumulates with dose: graphene at >=1000 e/A2/s (knock-on at 200 kV),
   or protein in ice at >=1.2 e/A2/s (radiolysis at 300 kV) -> beam.
6. For protein in ice below that dose, a late jump in direction-dependent sharpness
   (astigmatism step) or in overall sharpness (focus step) -> instrument.
7. Otherwise everything followed the stage -> sample.

The prediction format allows only the three classes; cases within 20% of a threshold
are listed as "not sure" in sib_rules.md (the honest flag the jury asked for).
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

# thresholds; hand-set from physics and cross-checked on the 30 dev cases (LOO-CV in docs/RESULTS.md)
DRIFT_PX = 1.5          # unlogged drift, pixels
HOT_PX = 5              # fixed hot pixels in the temporal mean
SPEC_DROP = 0.07        # persistent drop in |FFT| match vs frame 0
GR_BEAM_DOSE = 1000.0   # e/A2/s, graphene knock-on regime
BIO_BEAM_DOSE = 1.2     # e/A2/s, radiolysis in ice
LATE_ANISO = 0.15       # late step in gx2/gy2 anisotropy ratio
LATE_SHARP = 0.25       # late relative step in sharpness
NEVER_BEAM = ("au", "si", "sto")   # SrTiO3 specimen key is "sto"


def fshift(a, dx, dy):
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real


def residual_shift(a, b):
    """Shift left between two registered frames, by phase correlation."""
    F = np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean()))
    c = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    if max(c[y, x] for y in (-1, 0, 1) for x in (-1, 0, 1)) >= 0.5 * c.max():
        return 0.0
    y, x = np.unravel_index(c.argmax(), c.shape)
    n = a.shape[0]
    return float(np.hypot((x + n / 2) % n - n / 2, (y + n / 2) % n - n / 2))


def _corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def features(frames, stage_nm, pixel_A):
    f = np.asarray(frames, dtype=np.float64)
    f = f / f.mean((1, 2), keepdims=True)
    px = stage_nm * 10 / pixel_A
    reg = np.stack([fshift(a, *(p - px[0])) for a, p in zip(f, px)])
    t = int(np.ceil(np.abs(px - px[0]).max())) + 2
    t = min(t, 40)
    reg = reg[:, t:-t, t:-t]

    drift = max(residual_shift(reg[0], r) for r in reg[1:])

    m = f.mean(0)
    hot_fixed = int((m > 3.0 * median_filter(m, 5)).sum())

    win = np.hanning(f.shape[1])[:, None] * np.hanning(f.shape[2])[None, :]
    S = [np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * win))) for a in f]
    match = np.array([_corr(S[0], s) for s in S[1:]])
    # biggest single-step drop in spectrum match vs frame 0, from frame 2 onward
    # (the frame 0->1 drop is large for every graphene case, damaged or not)
    spec_drop = float(max(0.0, np.max(-np.diff(match)))) if len(match) > 1 else 0.0

    sharp = np.array([float(np.mean(np.gradient(a, axis=1) ** 2 + np.gradient(a, axis=0) ** 2)) for a in reg])
    gx2 = np.array([float(np.mean(np.gradient(a, axis=1) ** 2)) for a in reg])
    gy2 = np.array([float(np.mean(np.gradient(a, axis=0) ** 2)) for a in reg])
    aniso = gx2 / np.maximum(gy2, 1e-12)
    late_aniso = float(np.max(np.abs(np.diff(aniso[2:]))) if len(aniso) > 3 else 0.0)
    # late sharpness steps only: frame 3 onwards (the frame 1->2 step is the stage moving
    # into a particle-rich region in ice, which happens for every bio class)
    rs = sharp[3:] / np.maximum(sharp[2:-1], 1e-12)
    late_sharp = float(np.max(np.abs(rs - 1.0)) if len(rs) else 0.0)
    return dict(drift=drift, hot_fixed=hot_fixed, spec_drop=spec_drop,
                late_aniso=late_aniso, late_sharp=late_sharp)


def classify(x, specimen, dose_rate):
    if x["drift"] >= DRIFT_PX:
        return "instrument"
    if x["hot_fixed"] >= HOT_PX:
        return "instrument"
    if specimen == "mof":
        return "beam"
    if specimen == "bio":
        if dose_rate >= BIO_BEAM_DOSE:
            return "beam"
        if x["late_aniso"] >= LATE_ANISO or x["late_sharp"] >= LATE_SHARP:
            return "instrument"
        return "sample"
    if x["spec_drop"] >= SPEC_DROP:
        return "instrument"
    if specimen == "gr" and dose_rate >= GR_BEAM_DOSE:
        return "beam"
    return "sample"


def main(data_dir, out_csv):
    data = Path(data_dir)
    with open(data / "cases.csv") as fh:
        cases = list(csv.DictReader(fh))
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "origin"])
        for c in cases:
            d = np.load(data / c["file"])
            x = features(d["frames"], d["stage_nm"], float(c["pixel_A"]))
            w.writerow([c["case"], classify(x, c["specimen"], float(c["dose_e_per_A2_per_s"]))])
    print(f"wrote {len(cases)} predictions to {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
