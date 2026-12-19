"""Generate labeled five-frame series with the organizer's own simulator (TEM-view, pinned commit).

Each series mirrors the public challenge geometry: 5 frames, 2 s apart, 224x224 simulated then binned to
112x112, Poisson counts, stage log with 0.02 nm readout error. Nuisance settings (defocus, corrector, stage path,
dose, counts) are randomized so a classifier cannot learn one fixed rendering.

Labels are the generation regime (what we did), not an observed damage state:
  sample      stage moves only; beam on between frames at the series dose rate (as in the kit)
  instrument  the same, plus one of: focus step, astigmatism step, unlogged drift, hot pixels, column gain
              (optical changes and drift act during acquisition; hot pixels and column gain after Poisson noise)
  beam        the same beam-on evolution, but in the damaging dose regime (see make_series)
The beam is blanked only while the specimen settles before frame 1. No series is filtered by visible damage;
change_clean is recorded for inspection only. Write to a fresh --out directory; per-seed metadata is overwritten.

    python generate.py --out synth --n 300 --seed 1
"""
import argparse, csv, json, os, sys, time
from pathlib import Path
import numpy as np

from paths import TEMVIEW_KIT as KIT, DATA, STATS
KIT = str(KIT)
sys.path.insert(0, KIT)
import temview_kit as tk  # noqa: E402

ALLOWED = {"mof": ["beam"], "au": ["sample", "instrument"], "si": ["sample", "instrument"],
           "sto": ["sample", "instrument"], "gr": ["sample", "instrument", "beam"], "bio": ["sample", "instrument", "beam"]}
KINDS = ["focus", "astig", "drift", "hot", "column"]


BIO_JUMP = True
STATS = json.load(open(STATS))


def bin2(a):
    return a.reshape(112, 2, 112, 2).mean((1, 3))


def meta_rows(cases_csv):
    """Acquisition metadata only (specimen, kV, pixel, dose rate, counts) of all 90 public rows. No labels."""
    return list(csv.DictReader(open(cases_csv)))


def make_series(tem, row, origin, rng):
    sp, kv, pix = row["specimen"], int(row["kV"]), float(row["pixel_A"])
    fov = pix * 112 / 10
    st = STATS[sp]
    doses = np.array(st["dose"])
    # Dose regime. Graphene: knock-on needs more than ~86 kV (Meyer et al. 2012), so a beam series is drawn at
    # 200 kV and a non-beam one at either voltage. Radiolysis-limited specimens (bio): a damaging series sits in
    # the upper half of the observed exposure rates and a non-damaging one in the lower half (label-free split
    # at the median of all public rows). Crystals and the MOF use the observed range as is.
    if sp == "gr" and origin == "beam":
        kv = 200
    elif sp == "gr":
        kv = int(rng.choice([80, 200]))
    gd = doses[np.array(st["kV"]) == kv] if sp == "gr" else doses
    med = np.median(gd)
    if sp in ("bio", "gr") and origin == "beam":
        rate = float(rng.uniform(med, gd.max() * 1.2))
    elif sp in ("bio", "gr"):
        rate = float(rng.uniform(gd.min() * 0.8, med))
        if sp == "gr" and kv == 200:
            rate = float(rng.uniform(gd.min() * 0.05, gd.min() * 0.3))  # 200 kV graphene kept below damage
    else:
        rate = float(np.exp(rng.uniform(np.log(gd.min() * 0.8), np.log(gd.max() * 1.2))))
    counts = float(row["counts_per_px"]) * rng.uniform(0.6, 1.5)
    tem.fresh_specimen()
    corrector = bool(rng.random() < 0.7) if sp != "bio" else False
    tem.set(mode="tem", specimen=sp, kV=kv, fov_nm=fov, dose=rate, realistic=False, corrector=corrector,
            beam=True)
    df0 = tem.state()["defocus_nm"]
    span = 600.0 if sp == "bio" else 25.0
    df = df0 + rng.uniform(-span, span) * (0.5 if sp != "bio" else 1)
    tem.set(defocus_nm=df)
    tem.aberrations(A1=(0.0, 0.0))
    # settle with the beam blanked (temperature / holder transients) so frame 1 is a steady specimen
    tem.set(beam=False); tem.step(40); tem.set(beam=True)
    c_target = float(rng.choice(st["contrast"])) * rng.uniform(0.8, 1.25)

    kind, onset, info = None, None, {}
    if origin == "instrument":
        kind = KINDS[rng.integers(len(KINDS))]
        onset = int(rng.integers(2, 6))  # first frame (1-based) that shows the change
    step_sigma = float(np.sqrt(np.mean(np.square(st["step"]))))  # nm per interval, from the public stage logs
    true = np.zeros(2)
    stage_true, frames_clean = [], []
    drift_v = None
    if kind == "drift":
        ang = rng.uniform(0, 2 * np.pi)
        mag = rng.uniform(1.0, 4.0) * pix / 10  # 1-4 px per interval, in nm
        drift_v = mag * np.array([np.cos(ang), np.sin(ang)])
        info["drift_px_per_interval"] = round(mag * 10 / pix, 2)
    for k in range(5):
        if k > 0:
            mv = rng.normal(0, step_sigma, 2)
            if rng.random() < 0.05:
                mv[:] = 0.0
            lim = 30 * pix / 10  # keep the total excursion inside the common field (30 px)
            mv = np.clip(true + mv, -lim, lim) - true
            tem.move(float(mv[0]), float(mv[1]))
            true = true + mv
            if kind == "drift" and k + 1 >= onset:
                tem.move(float(drift_v[0]), float(drift_v[1]))  # real motion the log never records
            tem.step(40)  # 2 s at 50 ms per step with the beam on: dose accumulates in every class
            if kind in ("focus", "astig") and k + 1 == onset:
                if kind == "focus":
                    d = rng.choice([-1, 1]) * (rng.uniform(150, 600) if sp == "bio" else rng.uniform(4, 20))
                    tem.set(defocus_nm=df + d); info["defocus_step_nm"] = round(float(d), 1)
                else:
                    a = rng.uniform(80, 400) if sp == "bio" else rng.uniform(2, 12)
                    ang = rng.uniform(0, 180)
                    tem.aberrations(A1=(float(a), float(ang))); info["astig_nm"] = round(float(a), 1)
        stage_true.append(true.copy())
        frames_clean.append(bin2(tem.acquire().image.astype(np.float64)))
    clean = np.stack(frames_clean)
    norm = clean / clean.mean((1, 2), keepdims=True)
    # match the first-frame contrast of real inputs of this specimen (label-free statistic of the 90 public
    # frames); the simulator default renders 2-9x less contrast than the released series
    c_sim = float(norm[0].std())
    norm = np.clip(1 + (norm - 1) * (c_target / max(c_sim, 1e-6)), 0.02, None)
    norm = norm / norm.mean((1, 2), keepdims=True)
    # Class-independent nuisance measured in the public inputs (label-free): in 20 of 21 apoferritin series the
    # image contrast rises x1.33-1.52 between frames 2 and 3, at every exposure rate and in all three labeled
    # classes. Reproduce it so a classifier learns to ignore it.
    if sp == "bio" and BIO_JUMP and rng.random() < 0.95:
        r = rng.uniform(1.33, 1.52)
        norm[2:] = np.clip(1 + (norm[2:] - 1) * r, 0.02, None)
        norm = norm / norm.mean((1, 2), keepdims=True)
        info["bio_contrast_jump"] = round(float(r), 3)
    frames = rng.poisson(norm * counts).astype(np.float64)
    if kind == "hot":
        n = int(rng.integers(4, 30)); ys, xs = rng.integers(0, 112, n), rng.integers(0, 112, n)
        gain = rng.uniform(3, 12, n)
        for k in range(onset - 1, 5):
            frames[k, ys, xs] = frames[k, ys, xs] * gain + counts * gain
        info["hot_pixels"] = n
    if kind == "column":
        x = int(rng.integers(5, 107)); g = rng.choice([-1, 1]) * rng.uniform(0.12, 0.6)
        frames[onset - 1:, :, x] *= (1 + g); info["column_gain"] = round(float(g), 2)
    frames = np.clip(np.round(frames), 0, 65535).astype(np.uint16)
    stage_log = np.array(stage_true) + rng.normal(0, 0.02, (5, 2))
    stage_log -= stage_log[0]
    # noise-free change after undoing the true stage motion, interior only: the size of what a perfect
    # observer could see (used to drop "beam" series whose damage is invisible at this dose)
    ptrue = np.array(stage_true) * 10 / pix
    t = int(np.ceil(np.abs(ptrue).max())) + 6
    ky, kx = np.meshgrid(np.fft.fftfreq(112), np.fft.fftfreq(112), indexing="ij")
    reg = [np.fft.ifft2(np.fft.fft2(norm[k]) * np.exp(-2j * np.pi * (kx * ptrue[k, 0] + ky * ptrue[k, 1]))).real
           for k in range(5)]
    base = reg[0][t:-t, t:-t] if t < 50 else reg[0]
    v0 = max(float(np.var(base)), 1e-12)
    change_clean = [float(np.mean(((r[t:-t, t:-t] if t < 50 else r) - base) ** 2) / v0) for r in reg[1:]]
    snr_clean = float(v0 * counts)  # signal variance over Poisson variance per pixel
    meta = dict(specimen=sp, kV=kv, pixel_A=pix, kV_used=kv, dose_e_per_A2_per_s=round(rate, 4), counts_per_px=round(counts, 1),
                origin=origin, kind=kind or ("dose" if origin == "beam" else "none"), onset=onset,
                defocus_nm=round(float(df), 1), corrector=corrector, change_clean=change_clean, snr_clean=snr_clean, **info)
    return frames, stage_log.astype(np.float32), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--specimen", default=None, help="restrict to one specimen")
    ap.add_argument("--cases", default=str(DATA / "cases.csv"))
    a = ap.parse_args()
    out = Path(a.out); (out / "series").mkdir(parents=True, exist_ok=True)
    rows = meta_rows(a.cases)
    if a.specimen:
        rows = [r for r in rows if r["specimen"] == a.specimen]
    rng = np.random.default_rng(a.seed)
    tem = tk.connect()
    metas = []
    t0 = time.time()
    tmp = out / f".meta_{a.seed:02d}.partial"
    tmp.unlink(missing_ok=True)
    for i in range(a.n):
        row = rows[rng.integers(len(rows))]
        origin = ALLOWED[row["specimen"]][rng.integers(len(ALLOWED[row["specimen"]]))]
        frames, stage, meta = make_series(tem, row, origin, rng)
        name = f"s{a.seed:02d}-{i:04d}"
        np.savez_compressed(out / "series" / f"{name}.npz", frames=frames, stage_nm=stage)
        meta = dict(case=name, file=f"series/{name}.npz", **meta)
        metas.append(meta)
        with open(tmp, "a") as f:
            f.write(json.dumps(meta) + "\n")
        if i % 20 == 0:
            print(i, meta["specimen"], meta["origin"], meta["kind"], round(time.time() - t0, 1), flush=True)


    tmp.replace(out / f"meta_{a.seed:02d}.jsonl")  # complete seeds only


if __name__ == "__main__":
    main()
