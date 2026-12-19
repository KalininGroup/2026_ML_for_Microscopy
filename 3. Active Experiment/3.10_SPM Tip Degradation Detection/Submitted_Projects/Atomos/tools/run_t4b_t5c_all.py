"""Run T4b (weaker-partner rate) and T5c (top/bottom lopsidedness) on all cached
train/val scans, plus a causal line-by-line T4b alarm check. ANALYSIS ONLY: the
report groups by sample_category, which the detector never may use.

Block tests exactly as Eryn's scripts: lines 0-96 vs a0..a0+200 with
a0 = min(onset+50, 800) (clean: 500).

Alarm check (T4b): per line counts on every line; at line y the partner rate over
the last N lines (y-N+1..y, causal), minus the lines 0-96 rate; needs >= 10 strong
peaks in the window. tau = just above the 3rd-highest clean max over lines 103-1023
(the official rule); first crossing -> valid / premature / missed.

Usage: python tools/run_t4b_t5c_all.py [--workers 4] [--limit N]
Writes cache/t4b_t5c_all.csv and cache/t4b_lines.npz.
"""
import argparse, csv, json, sys, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from team.shape_tests import (averaged, is_grating, REF, t5c_columns, t4b_setup,  # noqa: E402
                              t4b_line_counts, t4b_block)

WINDOWS = (30, 60)
NAMES = {0: "clean", 1: "blunting", 2: "fracture", 3: "double", 4: "debris"}


def sliding_rise(counts, N, base):
    """Causal: rise[y] = partner rate over lines y-N+1..y minus base; nan if < 10 strong."""
    c = np.vstack([np.zeros((1, 3)), np.cumsum(counts, 0)])
    y = np.arange(counts.shape[0]); lo = np.maximum(y - N + 1, 0)
    s = c[y + 1] - c[lo]
    ns = s[:, 0]; npart = s[:, 1] + s[:, 2]
    rate = np.where(ns >= 10, npart / np.maximum(ns, 1), np.nan)
    return rate - (base if np.isfinite(base) else 0.0)


def one(sid):
    d = np.load(ROOT / "cache" / "rows" / f"{sid}.npz")
    on = int(d["onset_line"]); pix = float(d["pixel_size_nm"]); cls = int(d["degradation_class"])
    z = averaged(d["trace"], d["retrace"])
    a0 = min(on + 50, 800) if on >= 0 else 500
    c_b, c_a = t5c_columns(z, pix, a0, a0 + 200)
    P, pbig = t4b_setup(z)
    counts = np.array([t4b_line_counts(z[y], P, pbig, pix) for y in range(z.shape[0])], dtype=float)
    rb, _, nb = t4b_block(counts[:REF]); ra, _, na = t4b_block(counts[a0:a0 + 200])
    lines = {N: sliding_rise(counts, N, rb) for N in WINDOWS}
    row = dict(scan_id=sid, split=str(d["split"]), cls=cls, sample=str(d["sample_category"]), pix=pix,
               onset=on, grating=is_grating(z), t5c_before=c_b, t5c_after=c_a,
               t4b_before=rb, t4b_after=ra, t4b_strong_before=nb, t4b_strong_after=na)
    return row, lines


def fmt_counts(v, thr):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return f"{int(np.sum(v > thr))}/{v.size}" if v.size else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ids = [e["scan_id"] for e in json.load(open(ROOT / "cache" / "rows" / "index.json"))]
    if a.limit:
        ids = ids[:a.limit]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        out = list(ex.map(one, ids))
    print(f"{len(out)} scans in {time.time() - t0:.0f} s")
    rows = [o[0] for o in out]
    if a.limit:
        return
    with open(ROOT / "cache" / "t4b_t5c_all.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez(ROOT / "cache" / "t4b_lines.npz", ids=np.array(ids),
             **{f"rise{N}": np.array([o[1][N] for o in out]) for N in WINDOWS})

    samples = sorted(set(r["sample"] for r in rows))
    cls_order = [0, 1, 2, 3, 4]

    # ---------------- T4b block test (Eryn's protocol): rise > 0.2
    print("\n== T4b block test: partner rate rise > 0.2 (scans / n), train+val ==")
    print(f"{'sample':18s}" + "".join(f"{NAMES[c]:>10s}" for c in cls_order))
    for s in samples + ["ALL"]:
        cells = []
        for c in cls_order:
            g = [r for r in rows if (s == "ALL" or r["sample"] == s) and r["cls"] == c]
            cells.append(fmt_counts([r["t4b_after"] - r["t4b_before"] for r in g], 0.2) if g else "-")
        print(f"{s[:18]:18s}" + "".join(f"{x:>10s}" for x in cells))
    for sp in ("train", "val"):
        g = [r for r in rows if r["split"] == sp]
        print(f"  {sp}: " + "  ".join(f"{NAMES[c]} {fmt_counts([r['t4b_after'] - r['t4b_before'] for r in g if r['cls'] == c], 0.2)}" for c in cls_order))

    # ---------------- T5c block test
    print("\n== T5c block test: after-value > 0.18 (scans / n), train+val ==")
    print(f"{'sample':18s}" + "".join(f"{NAMES[c]:>10s}" for c in cls_order))
    for s in samples + ["ALL"]:
        cells = []
        for c in cls_order:
            g = [r for r in rows if (s == "ALL" or r["sample"] == s) and r["cls"] == c]
            cells.append(fmt_counts([r["t5c_after"] for r in g], 0.18) if g else "-")
        print(f"{s[:18]:18s}" + "".join(f"{x:>10s}" for x in cells))
    bead = [r for r in rows if r["sample"] == "beads"]
    print("  beads detail (before -> after):")
    for c in cls_order:
        print(f"    {NAMES[c]:9s} " + ", ".join(f"{r['scan_id'].replace('scan_', '')} {r['t5c_before']:.2f}->{r['t5c_after']:.2f}"
                                          for r in bead if r["cls"] == c))

    # ---------------- T4b alarm check
    for N in WINDOWS:
        rise = {r["scan_id"]: o[1][N] for r, o in zip(rows, out)}
        def peak(sid):
            v = rise[sid][103:]
            return float(np.nanmax(v)) if np.isfinite(v).any() else -np.inf
        clean = sorted(((peak(r["scan_id"]), r["scan_id"], r["sample"]) for r in rows if r["cls"] == 0), reverse=True)
        tau = clean[2][0] + 1e-9
        print(f"\n== T4b alarm check, window {N} lines ==")
        print("worst clean moments (max rise over lines 103-1023): " +
              ", ".join(f"{s.replace('scan_', '')} ({smp}) {p:+.2f}" for p, s, smp in clean[:6]))
        print(f"tau = {tau:.3f}")
        by = defaultdict(lambda: defaultdict(int)); lat = defaultdict(list)
        for r in rows:
            if r["cls"] == 0:
                continue
            v = rise[r["scan_id"]].copy(); v[:103] = np.nan
            hit = np.where(np.nan_to_num(v, nan=-9) >= tau)[0]
            if not hit.size:
                o = "missed"
            elif hit[0] < r["onset"]:
                o = "premature"
            else:
                o = "valid"; lat[r["cls"]].append(hit[0] - r["onset"])
            by[r["cls"]][o] += 1
        for c in (1, 2, 3, 4):
            L = lat[c]
            print(f"  {NAMES[c]:9s} valid {by[c]['valid']:2d}  premature {by[c]['premature']:2d}  missed {by[c]['missed']:2d}"
                  + (f"   latency median {np.median(L):.0f}" if L else ""))


if __name__ == "__main__":
    main()
