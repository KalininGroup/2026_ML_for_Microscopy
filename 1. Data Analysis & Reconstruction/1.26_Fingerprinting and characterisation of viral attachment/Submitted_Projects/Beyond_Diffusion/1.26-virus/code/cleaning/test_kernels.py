"""Unit + integration tests for the gap-QC kernels (brute-force cross-checks)."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from vtclean import CleaningConfig
from vtclean import gapqc, spotpass

pd.set_option("display.width", 250, "display.max_columns", 60)
rng = np.random.default_rng(0)
FAILS = []


def same_val(a, b):
    """Equal, treating NaN == NaN as True."""
    fa, fb = np.float64(a), np.float64(b)
    if np.isnan(fa) or np.isnan(fb):
        return np.isnan(fa) and np.isnan(fb)
    return bool(np.isclose(fa, fb))


def check(name, cond, extra=""):
    print(("  OK   " if cond else "  FAIL ") + name + ("" if cond else f"  {extra}"))
    if not cond:
        FAILS.append(name)


# ---------------------------------------------------------------- ranges_to_indices
print("== ranges_to_indices ==")
for _ in range(200):
    s = rng.integers(0, 50, size=rng.integers(0, 8))
    l = rng.integers(0, 6, size=len(s))
    got = gapqc.ranges_to_indices(s, l)
    exp = np.concatenate([np.arange(a, a + b) for a, b in zip(s, l)]) if len(s) and l.sum() else np.empty(0, np.int64)
    if not np.array_equal(got, exp):
        check("ranges_to_indices", False, f"{s} {l} -> {got} != {exp}")
        break
else:
    check("ranges_to_indices (200 random cases)", True)


# -------------------------------------------------- brute-force track metrics
def brute_track(frames, dt, W, bad_thr):
    f = np.sort(np.asarray(frames))
    uniq = np.unique(f)
    first, last = f[0], f[-1]
    expected = last - first + 1
    missing = expected - len(uniq)
    d = np.diff(f)
    mask = np.ones(expected, np.int8)
    mask[uniq - first] = 0
    wf = [mask[i:i + W].mean() for i in range(expected - W + 1)] if expected >= W else []
    # longest run of consecutive detected frames
    best, cur = 1, 1
    for k in range(1, len(uniq)):
        cur = cur + 1 if uniq[k] - uniq[k - 1] == 1 else 1
        best = max(best, cur)
    return dict(
        expected=expected, missing=missing,
        max_consec_missing=int(max(d) - 1) if len(d) and max(d) > 1 else 0,
        n_gap_events=int((d > 1).sum()),
        n_pairs=int((d == 1).sum()),
        n_triplets=int(((d[:-1] == 1) & (d[1:] == 1)).sum()) if len(d) > 1 else 0,
        longest_run=best,
        n_win=len(wf),
        max_w=max(wf) if wf else np.nan,
        med_w=float(np.median(wf)) if wf else np.nan,
        p90_w=float(np.percentile(wf, 90)) if wf else np.nan,
        n_bad=int(sum(1 for v in wf if v > bad_thr)),
    )


print("\n== track_frame_metrics + window_metrics vs brute force ==")
ok_all = True
for trial in range(300):
    W, bad_thr, dt = int(rng.integers(1, 7)), 0.3, 0.02
    ntr = int(rng.integers(1, 5))
    tracks = []
    for t in range(ntr):
        n = int(rng.integers(1, 25))
        fr = np.sort(rng.choice(np.arange(0, 40), size=min(n, 40), replace=False))
        tracks.append(fr)
    codes = np.concatenate([np.full(len(f), i) for i, f in enumerate(tracks)]).astype(np.int64)
    frames = np.concatenate(tracks).astype(np.int64)
    order = np.lexsort((frames, codes))
    codes, frames = codes[order], frames[order]
    tm = gapqc.track_frame_metrics(codes, frames, ntr, dt)
    mo, _m, cs = gapqc.occupancy_mask(codes, frames, tm["first_frame_obs"], tm["expected_frames_obs"])
    win = gapqc.window_metrics(mo, tm["expected_frames_obs"], cs, W, bad_thr, ntr)
    for t, fr in enumerate(tracks):
        b = brute_track(fr, dt, W, bad_thr)
        got = dict(expected=tm["expected_frames_obs"][t], missing=tm["missing_frames_obs"][t],
                   max_consec_missing=tm["max_consec_missing"][t], n_gap_events=tm["n_gap_events"][t],
                   n_pairs=tm["n_valid_pairs"][t], n_triplets=tm["n_valid_triplets"][t],
                   longest_run=tm["longest_run_frames"][t], n_win=win["n_evaluated_windows"][t],
                   max_w=win["max_local_gap_density"][t], med_w=win["median_local_gap_density"][t],
                   p90_w=win["p90_local_gap_density"][t], n_bad=win["n_bad_windows"][t])
        for k in b:
            a, c = b[k], got[k]
            if not same_val(a, c):
                print(f"  trial {trial} track {t} key {k}: brute={a} got={c} frames={fr} W={W}")
                ok_all = False
                break
        if not ok_all:
            break
    if not ok_all:
        break
check("track metrics match brute force (300 random movies)", ok_all)


# --------------------------------------------------- brute-force segment metrics
print("\n== segment_metrics vs brute force ==")
ok_all = True
for trial in range(200):
    W, bad_thr, dt = int(rng.integers(1, 6)), 0.3, 0.02
    n = int(rng.integers(3, 30))
    fr = np.sort(rng.choice(np.arange(0, 45), size=min(n, 45), replace=False)).astype(np.int64)
    codes = np.zeros(len(fr), np.int64)
    tm = gapqc.track_frame_metrics(codes, fr, 1, dt)
    pts_off = gapqc.group_offsets(tm["n_spots_obs"])
    mo, _m, cs = gapqc.occupancy_mask(codes, fr, tm["first_frame_obs"], tm["expected_frames_obs"])
    nseg = int(rng.integers(1, 5))
    a = np.sort(rng.integers(1, len(fr) + 1, size=nseg))
    b = np.array([int(rng.integers(x, len(fr) + 1)) for x in a])
    sm = gapqc.segment_metrics(np.zeros(nseg, np.int64), a.astype(float), b.astype(float),
                               pts_off, fr, codes, tm["n_spots_obs"], mo,
                               tm["first_frame_obs"], cs, W, bad_thr, dt)
    for k in range(nseg):
        sub = fr[a[k] - 1:b[k]]
        exp = sub[-1] - sub[0] + 1
        d = np.diff(sub)
        mask = np.ones(exp, np.int8); mask[sub - sub[0]] = 0
        wf = [mask[i:i + W].mean() for i in range(exp - W + 1)] if exp >= W else []
        want = dict(seg_expected_frames=exp, seg_missing_frames=exp - len(sub),
                    seg_max_consec_missing=int(max(d) - 1) if len(d) and max(d) > 1 else 0,
                    seg_n_valid_pairs=int((d == 1).sum()),
                    seg_n_valid_triplets=int(((d[:-1] == 1) & (d[1:] == 1)).sum()) if len(d) > 1 else 0,
                    seg_n_evaluated_windows=len(wf),
                    seg_max_local_gap_density=max(wf) if wf else np.nan,
                    seg_n_bad_windows=int(sum(1 for v in wf if v > bad_thr)))
        for kk, vv in want.items():
            got = sm[kk][k]
            if not same_val(vv, got):
                print(f"  trial {trial} seg {k} {kk}: brute={vv} got={got} fr={sub} W={W}")
                ok_all = False; break
        if not ok_all: break
    if not ok_all: break
check("segment metrics match brute force (200 random tracks)", ok_all)


# ------------------------------------------------------------- real movie check
print("\n== real movie: Calu3_D1_W7_30min_m01 ==")
cfg = CleaningConfig()
root = cfg.root_path
mv = pd.read_csv(root / "metadata" / "movies.csv")
row = mv[mv.movie_id == "Calu3_D1_W7_30min_m01"].iloc[0]
path = root / "wells" / "Calu3_D1_W7_OmicronBA1" / "spots" / "Calu3_D1_W7_30min_m01.parquet"
segs = pd.read_parquet(root / "tables" / "segments_all.parquet", columns=spotpass.SEG_IN_COLS)
segs = segs[segs.movie_id == row.movie_id]
W = cfg.window_size(row.frame_interval_s)
t0 = time.time()
tdf, sdf = spotpass._process_movie(str(path), row.movie_id, float(row.frame_interval_s), W,
                                   cfg.BAD_WINDOW_GAP_THRESHOLD, segs)
print(f"  {len(tdf)} tracks, {len(sdf)} segments, W={W}, {time.time()-t0:.2f}s")

tr = pd.read_parquet(root / "tables" / "tracks_all.parquet")
tr = tr[tr.movie_id == row.movie_id].set_index("track_id")
j = tdf.set_index("track_id").join(tr[["n_spots", "start_frame", "end_frame", "n_gaps"]], how="inner")
check("all tracks found", len(j) == len(tr) == len(tdf), f"{len(j)} {len(tr)} {len(tdf)}")
check("n_spots matches metadata", (j.n_spots_obs == j.n_spots).all())
check("start_frame matches", (j.first_frame_obs == j.start_frame).all())
check("end_frame matches", (j.last_frame_obs == j.end_frame).all())
check("missing_frames == n_gaps", (j.missing_frames_obs == j.n_gaps).all())
check("no duplicate frames", (j.n_dup_frames_obs == 0).all())
check("no bad xy", (j.n_bad_xy_spots == 0).all())
check("time/frame dev tiny", j.max_time_frame_dev_s.max() < 1e-9, str(j.max_time_frame_dev_s.max()))

sj = sdf.set_index(["track_id", "analysis", "seg_idx"]).join(
    segs.set_index(["track_id", "analysis", "seg_idx"])[["start_frame", "end_frame", "n_points"]])
check("segment index valid", sj.seg_index_valid.all())
check("segment start_frame matches", (sj.seg_first_frame_obs == sj.start_frame).all())
check("segment end_frame matches", (sj.seg_last_frame_obs == sj.end_frame).all())
check("segment n_points consistent", (sj.seg_expected_frames >= sj.n_points).all())

print("\n" + ("ALL TESTS PASSED" if not FAILS else f"FAILURES: {FAILS}"))
sys.exit(1 if FAILS else 0)
