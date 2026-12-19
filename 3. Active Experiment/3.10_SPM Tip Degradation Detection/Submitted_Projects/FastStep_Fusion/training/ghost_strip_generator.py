# -*- coding: utf-8 -*-
"""Generate simulated 384-line strips (clean / double_tip) with official simulator and
extract ghost2 features with the SAME extractor used on real scans.

Uses the synthseq generator's procedural look-alike surfaces (read-only import) so the
domain mix includes analytic + rough/filament/blob/terrace look-alikes.
"""
import json, os, sys, time, argparse, warnings
from pathlib import Path
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent                 # training/
REPO = HERE.parent                                     # repository root
SYNTHSEQ = HERE / "synthseq"
# Extracted Challenge 3.10 participant package (not redistributed in this repository).
PKG = Path(os.environ.get("CHALLENGE_PKG", str(REPO.parent / "participant_package"))).resolve()
CACHE = HERE / "cache"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SYNTHSEQ))
sys.path.insert(0, str(REPO / "submission_v7"))
sys.path.insert(0, str(PKG / "code"))
import ghost_feats as G  # noqa: E402

N_LINES = 384
OBS_THR = 0.3
BASE_SEED = 20261219


def make_meta(idx, base_seed=BASE_SEED):
    rng = np.random.Generator(np.random.PCG64([base_seed, int(idx)]))
    cls = 3 if (idx % 2 == 1) else 0
    pitch = float([1.0, 5.0][int(rng.integers(2))])
    proc = int(rng.random() < (0.5 if cls == 0 else 0.45))
    onset = int(rng.integers(120, 245)) if cls == 3 else -1
    return dict(idx=int(idx), cls=cls, pitch=pitch, proc=proc, onset=onset,
                seed=int(rng.integers(0, 2 ** 62)), tip_seed=int(rng.integers(0, 2 ** 62)),
                surf_seed=int(rng.integers(0, 2 ** 62)), conf_seed=int(rng.integers(0, 2 ** 62)))


def build_raw(meta, g, tips, twin, surfaces):
    n = N_LINES; pitch = float(meta["pitch"]); cls = int(meta["cls"])
    base = tips.TipState()
    kind = tips.CLASSES[cls]
    if cls == 0:
        schedule = tips.hold_tip_state(base, n)
        tip_params = {}
    else:
        _, smeta = tips.sample_tip_schedule(kind, seed=meta["tip_seed"], pixel_size_nm=pitch,
                                            n_lines=1024, base=base)
        tip_params = smeta["tip_params"]
        schedule = tips.tip_schedule(kind, meta["onset"], n_lines=n, base=base, **tip_params)
    if meta["proc"]:
        rng = np.random.Generator(np.random.PCG64([int(meta["surf_seed"]), 3]))
        cat = g.PROC_STYLES[int(rng.choice(len(g.PROC_STYLES), p=g.PROC_P))]
        band = g.proc_surface(cat, rng, n=n, nx=1024, pitch=pitch)
    else:
        cat = g.CATS[int(np.random.Generator(np.random.PCG64([int(meta["seed"]), 11])).integers(len(g.CATS)))]
        S = surfaces.generate_surface(cat, seed=int(meta["surf_seed"]), pixel_size_nm=pitch)
        ybar = int(meta["surf_seed"] % (1024 - n + 1))
        band = S[ybar:ybar + n].copy()
    conf = twin.sample_confounders(int(meta["conf_seed"]))
    rate = twin.sample_line_rate_hz(int(meta["seed"]), pitch)
    scan = twin.simulate_scan(band, schedule, pitch, seed=int(meta["seed"]), confounders=conf,
                              line_rate_hz=rate)
    tr = scan["height_trace"].astype(np.float64); rt = scan["height_retrace"].astype(np.float64)
    if cls == 0:
        fol = -1
    else:
        healthy = twin.dilate_rows(band, tips.hold_tip_state(base, n), pitch,
                                   scan_angle_deg=0).astype(np.float64) + base.z_offset_nm
        D = np.max(np.abs(scan["ideal"].astype(np.float64) - healthy), axis=1)
        hits = np.flatnonzero(D > OBS_THR)
        fol = int(hits[0]) if hits.size else -1
    return tr, rt, fol, tip_params, cat


def work(job):
    idx, outdir = job
    out_file = Path(outdir) / f"strip_{idx:04d}.npz"
    if out_file.exists():
        return idx, 0.0, -1
    t0 = time.time()
    import generator as g
    from simulator import surfaces, tips, twin
    meta = make_meta(idx)
    tr, rt, fol, tip_params, cat = build_raw(meta, g, tips, twin, surfaces)
    F = G.ghost2_feats(tr, rt, float(meta["pitch"]))
    ny = tr.shape[0]
    if meta["cls"] == 3:
        rows = np.arange(103, ny)
    else:
        rows = np.arange(103, ny, 2)
    keys = [k for k in F if not k.endswith("_arr")]
    X = np.stack([np.asarray(F[k], np.float32)[rows] for k in keys], axis=1)
    np.savez_compressed(out_file, X=X, y=rows.astype(np.int16), keys=np.array(keys),
                        cls=np.int8(meta["cls"]), onset=np.int16(meta["onset"]),
                        fol=np.int16(fol), pitch=np.float32(meta["pitch"]), proc=np.int8(meta["proc"]),
                        cat=np.array([cat]), tip_params=json.dumps(tip_params))
    return idx, time.time() - t0, meta["cls"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--outdir", default=str(CACHE / "ghost_synth"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); done = 0; nfail = 0
    jobs = [(i, args.outdir) for i in range(args.n)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, dt, cls in ex.map(work, jobs, chunksize=1):
            if cls < 0:
                nfail += 1
            else:
                done += 1
            if done % 20 == 0 or done == args.n:
                print(done, "fail", nfail, "idx", idx, "dt", round(dt, 1), "elapsed", round(time.time() - t0, 1), flush=True)
    print("done", done, "fail", nfail, round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
