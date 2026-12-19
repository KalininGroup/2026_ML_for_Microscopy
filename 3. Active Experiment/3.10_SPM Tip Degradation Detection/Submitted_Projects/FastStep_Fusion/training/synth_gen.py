# -*- coding: utf-8 -*-
"""Generate synthetic Challenge 3.10 scans with the official simulator and extract per-line features.

Each scan is fully determined by its seeds/meta (stored in meta.jsonl), so raw height maps can be
regenerated on demand by `regen_scan(meta)`.  The 1024-line scans (all five labels, balanced by
`idx % 5`) were used to train the synthetic detector HistGBDT models in submission_v7/
(`det_synth_v1/v2/v3_model.npz`) and, with other seeds, the fresh-seed synthetic holdout.

Requires the organizers' extracted participant package (which is NOT redistributed here):
    <package-root>/code/simulator/{surfaces,tips,twin}.py
    <package-root>/code/evaluation/baseline.py

Usage:
    python training/synth_gen.py --package-root /path/to/extracted_package \
        --out work/synth --n 2000 --workers 4
Outputs:
    <out>/feat/syn_XXXXX.npz   per-line lr, levels, sigma, sharp, trdiff, zstd, R_true, cls, onset
    <out>/meta.jsonl           one JSON line per generated scan (seeds + metadata)
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

BASE_SEED = 20261215
N_LINES = 1024
CATS = tuple()
KINDS = tuple()


def load_simulator(package_root: str):
    """Import the official simulator and baseline helpers from the participant package."""
    global CATS, KINDS
    code_dir = str(Path(package_root) / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from simulator import surfaces, tips, twin  # noqa: F401
    from evaluation import baseline as bl  # noqa: F401
    CATS = tuple(surfaces.SURFACE_KINDS)  # beads linear_fibers circular_fibers pores bacteria grating
    KINDS = tuple(tips.CLASSES)           # clean gradual_blunting abrupt_fracture double_tip debris_pickup
    return surfaces, tips, twin, bl


def lr_rich(row_trace, row_retrace, pixel_size_nm, bl):
    """Official apparent_log_radius plus the residual level at each radius rung.

    The lr value is computed exactly as evaluation.baseline.apparent_log_radius;
    levels holds max(0, residual level) for every rung evaluated before the early
    exit (nan for rungs not reached)."""
    config = bl.CONFIG
    z, sigma = bl.combine_channels(row_trace, row_retrace)
    factor = max(1, int(round(pixel_size_nm / config["work_step_nm"])))
    if factor > 1:
        z = bl.upsample(z, factor)
    step = pixel_size_nm / factor
    threshold = max(config["noise_sigmas"] * sigma, config["residual_floor_nm"])
    kth = config["count"] * factor
    previous = 0.0
    levels = np.full(len(bl.RADII_NM), np.nan)
    for i, radius in enumerate(bl.RADII_NM):
        residual = z - bl.opening_1d(z, bl.cap_profile(radius, step, config["cap_fraction"]))
        level = np.partition(residual, -kth)[-kth]
        levels[i] = level
        if level > threshold:
            if i == 0:
                lr = float(bl._LOG_RADII[0])
            else:
                part = (threshold - previous) / (level - previous)
                lr = float(bl._LOG_RADII[i - 1] + part * (bl._LOG_RADII[i] - bl._LOG_RADII[i - 1]))
            return lr, levels, sigma, threshold
        previous = max(level, 0.0)
    return float("nan"), levels, sigma, threshold


def draw_meta(i, base_seed=BASE_SEED):
    """Deterministic draw of one synthetic scan's parameters (class balanced)."""
    rng = np.random.Generator(np.random.PCG64([base_seed, int(i)]))
    cls = int(i % 5)
    kind = KINDS[cls]
    cat = CATS[int(rng.integers(len(CATS)))]
    pitch = float([1.0, 5.0][int(rng.integers(2))])
    seed = int(rng.integers(0, 2 ** 62))
    tip_seed = int(rng.integers(0, 2 ** 62))
    surf_seed = int(rng.integers(0, 2 ** 62))
    conf_seed = int(rng.integers(0, 2 ** 62))
    return dict(idx=int(i), cls=cls, kind=kind, cat=cat, pitch=pitch, seed=seed,
                tip_seed=tip_seed, surf_seed=surf_seed, conf_seed=conf_seed)


def regen_scan(meta, package_root, surfaces, tips, twin):
    """Rebuild (surface, schedule, scan, schedule_meta) exactly from stored meta."""
    pitch = float(meta["pitch"])
    S = surfaces.generate_surface(meta["cat"], seed=int(meta["surf_seed"]), pixel_size_nm=pitch)
    schedule, smeta = tips.sample_tip_schedule(meta["kind"], seed=int(meta["tip_seed"]),
                                               pixel_size_nm=pitch, n_lines=N_LINES)
    conf = twin.sample_confounders(int(meta["conf_seed"]))
    rate = twin.sample_line_rate_hz(int(meta["seed"]), pitch)
    scan = twin.simulate_scan(S, schedule, pitch, seed=int(meta["seed"]), confounders=conf,
                              line_rate_hz=rate)
    return S, schedule, scan, smeta


def true_radius_per_line(schedule):
    R = np.empty(len(schedule), np.float64)
    for y, st in enumerate(schedule):
        R[y] = max(float(st.radius_nm), float(st.plateau_radius_nm))
    return R


def work(job):
    meta, out_dir, package_root = job
    out = Path(out_dir) / f"syn_{meta['idx']:05d}.npz"
    try:
        surfaces, tips, twin, bl = load_simulator(package_root)
        S, schedule, scan, smeta = regen_scan(meta, package_root, surfaces, tips, twin)
        tr = scan["height_trace"]
        rt = scan["height_retrace"]
        px = float(meta["pitch"])
        n = N_LINES
        lr = np.full(n, np.nan, np.float32)
        levels = np.full((n, len(bl.RADII_NM)), np.nan, np.float32)
        sigma = np.empty(n, np.float32)
        sharp = np.empty(n, np.float32)
        trdiff = np.empty(n, np.float32)
        zstd = np.empty(n, np.float32)
        for y in range(n):
            l, lv, sig, thr = lr_rich(tr[y], rt[y], px, bl)
            lr[y] = l
            levels[y] = lv
            sigma[y] = sig
            z, _ = bl.combine_channels(tr[y], rt[y])
            hp = z - gaussian_filter1d(z, 3.0)
            sharp[y] = np.sqrt(np.mean(hp * hp))
            d = tr[y].astype(np.float64) - rt[y].astype(np.float64)
            off = np.median(d)
            trdiff[y] = 1.4826 * np.median(np.abs(d - off)) / np.sqrt(2.0)
            zstd[y] = np.std(z)
        R_true = true_radius_per_line(schedule)
        onset = int(smeta["onset_line"])
        np.savez(out, lr=lr, levels=levels, sigma=sigma, sharp=sharp, trdiff=trdiff,
                 zstd=zstd, R_true=R_true.astype(np.float32),
                 cls=np.int64(meta["cls"]), onset=np.int64(onset),
                 first_observable_line=np.int64(meta.get("first_observable_line", -1)))
        meta2 = {**meta, "onset": onset, "tip_params": smeta["tip_params"],
                 "first_observable_line": int(meta.get("first_observable_line", -1))}
        return meta["idx"], "ok", meta2
    except Exception as e:  # noqa: BLE001
        return meta["idx"], "ERR " + repr(e), meta


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic 3.10 scans with the official simulator")
    ap.add_argument("--package-root", required=True,
                    help="path to the extracted Challenge 3.10 participant package (contains code/simulator)")
    ap.add_argument("--out", default="work/synth", help="output directory (default: work/synth)")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    load_simulator(args.package_root)  # validate the package path early
    out = Path(args.out)
    feat = out / "feat"
    feat.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.jsonl"
    done = set()
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["idx"])
            except Exception:  # noqa: BLE001
                pass
    jobs = []
    for i in range(args.start, args.start + args.n):
        if i in done:
            continue
        jobs.append((draw_meta(i), str(feat), args.package_root))
    print(f"jobs {len(jobs)} (already done {len(done)})", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex, open(meta_path, "a", encoding="utf-8") as mf:
        for k, (idx, status, m) in enumerate(ex.map(work, jobs, chunksize=4), 1):
            if status == "ok":
                mf.write(json.dumps(m, ensure_ascii=False) + "\n")
                mf.flush()
            else:
                print("ERR", idx, status, flush=True)
            if k % 25 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"{k}/{len(jobs)} elapsed {el:.0f}s eta {el / k * (len(jobs) - k):.0f}s", flush=True)
    print("done", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
