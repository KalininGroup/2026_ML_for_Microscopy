"""Challenge 3 (task 1.9) local harness. TRUTH.csv is held by the organizers, so this
(1) simulates cases with known truth on the pinned TEM-view, (2) predicts with the organizers' reference CTF
fitter + a minimal spot-indexing diffraction baseline, (3) writes files for the official score_analysis.py,
(4) writes predictions for the organizers' 92 cases (unscored: no truth).
Truth for local diffraction cases assumes the nominal lattice parameter (au 4.0782, si 5.431, sto 3.905 A)."""
import csv, sys, os
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repo/kit"))
os.environ.setdefault("TEMVIEW_ROOT", str(ROOT / "TEM-view"))
import temview_kit as tk

A0 = {"au": 4.0782, "si": 5.431, "sto": 3.905}
NS = range(1, 41)
ALLOWED = {"sto": [n for n in NS if n not in (7, 15, 23, 28, 31, 39)],
           "au": [3, 4, 8, 11, 12, 16, 19, 20, 24, 27, 32, 35, 36, 40],
           "si": [3, 8, 11, 16, 19, 24, 27, 32, 35, 40]}
COLS = ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"]


def noisy(img, counts, rng):
    return img if counts == "noise-free" else rng.poisson(np.clip(img, 0, None) / img.mean() * float(counts)).astype(np.float32)


def spots(p):
    p = p.astype(np.float64)
    cy, cx = np.unravel_index(p.argmax(), p.shape)
    w = p[cy - 3:cy + 4, cx - 3:cx + 4]
    yy, xx = np.mgrid[-3:4, -3:4]
    cy, cx = cy + (w * yy).sum() / w.sum(), cx + (w * xx).sum() / w.sum()
    Y, X = np.indices(p.shape)
    r = np.hypot(Y - cy, X - cx)
    cand = (p == maximum_filter(p, 7)) & (r > 8) & (r < min(p.shape) / 2 - 4)
    if not cand.any():
        return np.array([]), np.array([])
    cand &= p > 0.03 * p[cand].max()
    out, wts = [], []
    for y, x in zip(*np.nonzero(cand)):
        w = p[y - 2:y + 3, x - 2:x + 3]
        yy, xx = np.mgrid[-2:3, -2:3]
        out.append(np.hypot(y + (w * yy).sum() / w.sum() - cy, x + (w * xx).sum() / w.sum() - cx))
        wts.append(w.sum())
    return np.array(out), np.array(wts)


def diffraction(p, k_per_px, tol=0.006):
    """Chance-corrected hit rate: the share of spots that sit on an allowed reflection of the candidate lattice,
    minus the share a random spot would hit (dense reflection lists match by chance)."""
    r, w = spots(p)
    if len(r) == 0:
        return "au", A0["au"]
    d, w = 1.0 / (r * k_per_px), np.sqrt(w)
    lo, hi = 1.0 / (124 * k_per_px), 1.0 / (8 * k_per_px)  # d range the detector can show
    best = None
    for sp, a0 in A0.items():
        sq = np.sqrt(np.array(ALLOWED[sp]))
        for a in a0 * np.linspace(0.985, 1.015, 61):
            ratio = d[:, None] * sq[None, :] / a
            j = np.abs(ratio - 1).argmin(1); res = np.abs(ratio[np.arange(len(d)), j] - 1)
            hit = res < tol
            chance = min(1.0, ((a / sq > lo) & (a / sq < hi)).sum() * 2 * tol / np.log(hi / lo))
            score = float((w * hit).sum() / w.sum() - chance)
            if best is None or score > best[0]:
                a_fit = float((w * d * sq[j])[hit].sum() / w[hit].sum()) if hit.any() else a
                best = (score, sp, a_fit)
    return best[1], round(best[2], 4)


def main():
    rng = np.random.default_rng(0)
    tem = tk.connect()
    out = ROOT / "c3_local"
    out.mkdir(exist_ok=True)
    truth, pred, cases = [], [], []
    for i in range(40):  # part A: same recipe as the README (au on C, 200 kV, Cs 1.2 mm, 20 nm field)
        counts = ("50", "200", "1000", "noise-free")[i % 4]
        df, a1, ang = rng.uniform(-150, -20), rng.uniform(0, 40), rng.uniform(0, 180)
        tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, defocus_nm=float(df))
        tem.aberrations(A1=(float(a1), float(ang)))
        acq = tem.acquire()
        img = noisy(acq.image, counts, rng)
        r = tem.fit_ctf_image(img, acq.calibration["pixel_A"], 200, 1.2)
        c = f"ctf-L{i:03d}"
        truth.append(dict(case=c, defocus_nm=df, astigmatism_nm=a1, astigmatism_deg=ang))
        pred.append(dict(case=c, defocus_nm=r["defocus_nm"], astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"]))
        cases.append(dict(case=c, part="ctf", counts_per_px=counts))
    tem.aberrations(A1=(0, 0))
    i = 0
    for sp in A0:  # part B
        for cl in (600, 1500):
            tem.set(mode="diff", specimen=sp, kV=200, camera_length_mm=cl)
            acq = tem.acquire()
            for counts in ("50", "200", "1000", "noise-free"):
                p = noisy(acq.image, counts, rng)
                s, a = diffraction(p, acq.calibration["k_per_px_invA"])
                c = f"diff-L{i:03d}"; i += 1
                truth.append(dict(case=c, specimen=sp, a_A=A0[sp]))
                pred.append(dict(case=c, specimen=s, a_A=a))
                cases.append(dict(case=c, part="diffraction", counts_per_px=counts))
    for name, rows, cols in (("truth.csv", truth, COLS), ("predictions.csv", pred, COLS), ("cases.csv", cases, ["case", "part", "counts_per_px"])):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    # the organizers' 92 cases: predictions only (no truth available)
    D = ROOT / "repo/challenges/03-analysis-ground-truth/data"
    org, seen = [], {}
    for c in csv.DictReader(open(D / "cases.csv")):
        z = np.load(D / c["file"])
        if c["part"] == "ctf":
            r = tem.fit_ctf_image(z["image"], float(c["pixel_A"]), float(c["kV"]), float(c["Cs_mm"]))
            org.append(dict(case=c["case"], defocus_nm=r["defocus_nm"], astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"]))
        else:
            s, a = diffraction(z["pattern"], float(c["k_per_px_invA"]))
            org.append(dict(case=c["case"], specimen=s, a_A=a)); seen.setdefault(s, []).append(a)
    with open(out / "predictions_organizer_cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(org)
    print("organizer diffraction cases, baseline output (unscored):", {s: (len(v), round(min(v), 3), round(max(v), 3)) for s, v in seen.items()})
    tem.close()


if __name__ == "__main__":
    main()
