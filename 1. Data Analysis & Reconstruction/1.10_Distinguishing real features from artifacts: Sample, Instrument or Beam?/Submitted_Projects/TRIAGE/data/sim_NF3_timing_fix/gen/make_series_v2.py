"""Labelled practice series for challenge 1.10 from the TEM-view simulator, v2 + timing fix (17 Dec 2026).

    TEMVIEW_ROOT=/path/to/TEM-view python make_series_v2.py OUTDIR [N_TOTAL=100] [SEED=3]

v2 uses the microscope settings fitted to the organizers' 90 real cases (settings_fit/):
  * specimen thickness 10-35 nm for au, si, sto and mof (THICK below) (v1 data used 60-250 nm and came out far too sharp);
  * aberration corrector OFF (Cs 1.2 mm) for bio; ON (simulator default) for everything else;
  * |defocus| 50-110 nm underfocus.
Output has the organizers' layout (series/*.npz with frames 5x112x112 uint16 and stage_nm 5x2 float32, cases.csv)
plus dev_labels.csv (case, origin) and truth_details.csv (artifact, onset_frame, sizes and settings).
"""
import csv, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.environ.get("TEMVIEW_KIT", str(Path(__file__).resolve().parents[2] / "repos/TEM-view-hackathon-2026/kit")))
import temview_kit as tk

N, STEPS = 112, 40  # 112 px; 40 x 50 ms = 2 s between frames
# Timing fix: every real protein series has its built-in contrast/astigmatism step at frame pair 2->3, every sim one at
# 3->4. Waiting one interval (2 s) after fresh_specimen() before frame 0 lines the simulated timeline up with the real one.
PRE_STEPS = int(os.environ.get("PRE_STEPS", STEPS))
# pixel size (Å), counts per pixel, (kV, dose-rate range e/Å²/s) for beam and non-beam cases; from cases.csv
SPEC = {
    "gr":  dict(pix=0.2679, counts=(11000, 30000), beam=(200, 2500, 7600), calm=(80, 200, 1000)),
    "bio": dict(pix=1.7857, counts=(3000, 10000), beam=(300, 1.5, 4.0), calm=(300, 0.26, 0.92)),
    "mof": dict(pix=0.8929, counts=(400, 2950), beam=(300, 0.32, 2.3), calm=None),
    "au":  dict(pix=0.8929, counts=(400, 2800), beam=None, calm=(200, 2.8, 186)),
    "si":  dict(pix=0.8929, counts=(350, 2600), beam=None, calm=(200, 2.8, 186)),
    "sto": dict(pix=0.8929, counts=(800, 2850), beam=None, calm=(200, 2.8, 186)),
}


# thickness ranges (nm) tuned so the median contrast and fine detail match the real cases
THICK = {"au": (20, 28), "si": (20, 30), "sto": (25, 35), "mof": (14, 22)}


def optics(spec, u):
    """Fitted settings: corrector, thickness (nm), defocus (nm). u: two numbers in [0, 1) (thickness, defocus).
    Every value is set explicitly, so nothing carries over from the previous case."""
    if spec == "bio":
        return False, 15.0, -(80 + 40 * u[1])
    df = -(50 + 60 * u[1])
    if spec == "gr":
        return True, 15.0, df  # graphene: thickness doesn't change the image; fixed so it can't leak
    lo, hi = THICK[spec]
    return True, lo + (hi - lo) * u[0], df


def crop(img):
    y, x = (img.shape[0] - N) // 2, (img.shape[1] - N) // 2
    return img[y:y + N, x:x + N]


def series(tem, rng, spec, origin, art=None, onset=None, u=None):
    """u: 4 numbers in [0, 1) for dose, counts, thickness, defocus (random if None; stratified by make_balanced)."""
    p = SPEC[spec]
    u = rng.random(4) if u is None else u
    kV, lo, hi = p["beam"] if origin == "beam" else p["calm"]
    dose = float(np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * u[0]))
    counts = float(p["counts"][0] + (p["counts"][1] - p["counts"][0]) * u[1])
    corr, th, df = optics(spec, u[2:])
    kw = dict(mode="tem", specimen=spec, kV=kV, fov_nm=2 * N * p["pix"] / 10, dose=dose, corrector=corr, defocus_nm=df)
    kw["thickness_nm"] = th
    tem.set(**kw)
    tem.aberrations(A1=(0, 0))
    tem.fresh_specimen()
    if PRE_STEPS: tem.step(PRE_STEPS)  # timing fix (17 Dec): the organizers' frame 0 comes one 2 s interval after a fresh area
    th = tem.state()["thickness_nm"]
    size = 0.0
    if origin == "instrument":
        art = art or str(rng.choice(["focus", "astigmatism", "drift", "hot_pixels", "column"]))
        onset = onset or int(rng.integers(1, 5))
    else:
        art, onset = "", -1
    if origin == "beam":
        art = "knock-on" if spec == "gr" else "radiolysis"
    drift = rng.normal(0, 1, 2); drift *= rng.uniform(0.3, 2.0) / np.linalg.norm(drift)  # nm/frame, not logged
    stage = np.zeros((5, 2)); frames = []
    for k in range(5):
        if k > 0:
            move = rng.normal(0, 0.5, 2)
            stage[k] = stage[k - 1] + move
            if art == "drift" and k >= onset:
                move = move + drift; size = float(np.linalg.norm(drift))
            tem.move(*move)
            if art == "focus" and k == onset:
                size = float(rng.choice([-1, 1]) * rng.uniform(20, 200))
                tem.set(defocus_nm=df + size)
            if art == "astigmatism" and k == onset:
                size = float(rng.uniform(5, 50)); tem.aberrations(A1=(size, float(rng.uniform(0, 180))))
            tem.step(STEPS)
        frames.append(crop(np.asarray(tem.acquire(steps=1).image, dtype=np.float64)) * counts)
    frames = np.stack(frames)
    if art == "hot_pixels":  # fixed in detector coordinates from the onset on
        n = int(rng.integers(5, 31)); ys, xs = rng.integers(0, N, (2, n)); size = float(rng.uniform(5, 20))
        frames[onset:, ys, xs] *= size
    if art == "column":
        size = float(rng.uniform(1.3, 2.0)); frames[onset:, :, int(rng.integers(0, N))] *= size
    frames = np.clip(rng.poisson(np.clip(frames, 0, None)), 0, 65535).astype(np.uint16)
    log = stage + rng.normal(0, 0.02, stage.shape); log[0] = 0
    return frames, log.astype(np.float32), dict(specimen=spec, kV=kV, pixel_A=p["pix"], frame_interval_s=2.0,
        dose_e_per_A2_per_s=round(dose, 3), counts_per_px=round(counts), origin=origin, artifact=art,
        onset_frame=onset, artifact_size=round(size, 3), defocus_nm=round(df, 1), thickness_nm=round(float(th), 1),
        corrector=corr)


def main(out, total=100, seed=3):
    out = Path(out); (out / "series").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed); tem = tk.connect()
    origins = ["sample", "instrument", "beam"] * (total // 3 + 1)
    origins = list(rng.permutation(origins[:total]))
    rows = []
    for i, origin in enumerate(origins):
        pool = [s for s, p in SPEC.items() if p["beam" if origin == "beam" else "calm"]]
        spec = str(rng.choice(pool))
        frames, stage, meta = series(tem, rng, spec, origin)
        case = f"syn03-{i:03d}"
        np.savez_compressed(out / "series" / f"{case}.npz", frames=frames, stage_nm=stage)
        rows.append(dict(case=case, split="dev", file=f"series/{case}.npz", **meta))
        print(case, spec, origin, meta["artifact"], flush=True)
    pub = ["case", "split", "file", "specimen", "kV", "pixel_A", "frame_interval_s", "dose_e_per_A2_per_s", "counts_per_px"]
    for name, cols in (("cases.csv", pub), ("dev_labels.csv", ["case", "origin"]), ("truth_details.csv", list(rows[0]))):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]) if len(a) > 2 else 100, int(a[3]) if len(a) > 3 else 3)
