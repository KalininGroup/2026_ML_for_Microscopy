"""Bonus features for instrument kind + onset frame, computed from the raw .npz series (label-free).

Measurement code comes from the teammate's CisTem-approach package (code/bonus/tem_diagnosis, unchanged copy).
Only the families the kind model and the onset rules need are computed:
  D_  detector defects          hot-pixel jump, column jump, camera-fixed pixels (+ their onset frames)
  P_  stage log vs image        drift correlation gain, image-vs-log distance (+ drift onset frame)
  T_  change vs frame 0         correlation-loss step (stage-prior registration)
  R_  Thon-ring ratio           oscillation of the frame-k / frame-0 and pair power-spectrum ratios
  O_  onset curve               step position of the cumulative Poisson-normalised change (optics onset)
  E2_ ellipse (new, 18 Dec)     two-fold (cos 2theta) part of the log power-spectrum ratio, vs frame 0 and per pair
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tem_diagnosis import features as TF  # noqa: E402
from tem_diagnosis import onset as ON  # noqa: E402
from tem_diagnosis.io import load_cases  # noqa: E402

KEEP = ["D_hot_jump", "D_hot_onset", "D_col_jump", "D_col_onset", "D_camera_fixed", "P_drift_gain_max",
        "P_drift_onset", "P_imgonly_resid_nm_max", "T_loss_step", "R_osc0_max", "R_oscpair_max", "O_cum_onset_best"]


# ------------------------------------------------------------------ E2: ellipse (astigmatism) feature
def _spectra(frames):
    n = frames.shape[-1]
    w = np.outer(np.hanning(n), np.hanning(n))
    A = 2 * np.sqrt(frames.astype(float) + 3 / 8)                      # Anscombe: Poisson noise -> variance 1
    return np.stack([np.abs(np.fft.fft2((a - a.mean()) * w)) ** 2 for a in A])


def _rings(n, nr=12, f0=0.08, f1=0.45):
    fq = np.fft.fftfreq(n)
    fy, fx = np.meshgrid(fq, fq, indexing="ij")
    r, th = np.hypot(fx, fy), np.arctan2(fy, fx)
    ok = (np.abs(fx) > 2.5 / n) & (np.abs(fy) > 2.5 / n) & (fy > 0)  # half plane; axes dropped (column/row streaks)
    b = np.digitize(r, np.linspace(f0, f1, nr + 1))
    return [(np.cos(2 * th[(b == i) & ok]), np.sin(2 * th[(b == i) & ok]), np.nonzero(((b == i) & ok).ravel())[0])
            for i in range(1, nr + 1)]


def _twofold(Pi, Pj, rings):
    """Mean over rings of the cos2theta + sin2theta power of log(Pj/Pi), divided by the ring's leftover scatter
    (an F-like ratio: about 1 if the ratio has no elliptical part)."""
    R = np.log(Pj.ravel() + 1e-9) - np.log(Pi.ravel() + 1e-9)
    z = []
    for c, s, idx in rings:
        r = R[idx] - R[idx].mean()
        a, b = (r * c).sum() / (c * c).sum(), (r * s).sum() / (s * s).sum()
        res = r - a * c - b * s
        z.append((a * a * (c * c).sum() + b * b * (s * s).sum()) / (2 * res.var() + 1e-12))
    return float(np.mean(z))


def ellipse(frames):
    P = _spectra(frames)
    rings = _rings(P.shape[-1])
    to0 = [_twofold(P[0], P[k], rings) for k in range(1, len(P))]
    pair = [_twofold(P[k - 1], P[k], rings) for k in range(1, len(P))]
    return dict(E2_0max=max(to0), E2_pairmax=max(pair))


# ------------------------------------------------------------------ one case
def one(case):
    prep = TF.prepare(case)
    row = dict(case=case.case, specimen=case.specimen,
               artifact=case.truth.get("artifact", ""), onset_true=case.truth.get("onset_frame", ""))
    o, _ = TF.stage(case, prep); row.update(o)
    o, _ = TF.detector(case, prep); row.update(o)
    o, _ = TF.temporal(prep["A"], prep["s_post"], "T")[:2]; row.update(o)
    o, _ = TF.ratio_spectrum(prep["A"]); row.update(o)
    o, _ = ON.onset_family(prep); row.update(o)
    row.update(ellipse(case.frames))
    return {k: row[k] for k in ["case", "specimen", "artifact", "onset_true"] + KEEP + ["E2_0max", "E2_pairmax"]}


def _job(args):
    root, name = args
    return one(load_cases(root, cases=[name])[0])


def compute(root, split=None, workers=4):
    from multiprocessing import Pool
    import csv
    with open(Path(root) / "cases.csv") as f:
        names = [r["case"] for r in csv.DictReader(f) if not split or r["split"] == split]
    with Pool(workers) as p:
        return p.map(_job, [(str(root), n) for n in names], chunksize=2)
