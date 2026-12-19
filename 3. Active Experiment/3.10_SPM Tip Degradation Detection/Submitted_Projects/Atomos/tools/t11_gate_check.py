"""Run the streaming T11 lower-flank alarm (code/team/alarm_t11.py) on all 200 cached scans.

Usage:
  python tools/t11_gate_check.py                 # all scans, gate 2.5 -> cache/alarm_t11.npz + summary
  python tools/t11_gate_check.py --workers 2
  python tools/t11_gate_check.py --verify scan_train_069 scan_train_022 ...
        (gate disabled; prints the same line format as notebooks/flank_alarm_check.py)

sample_category / class / onset are used here for REPORTING only, never inside the stream.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from team.alarm_t11 import T11Stream  # noqa: E402

C = ROOT / 'cache' / 'rows'
CLS = ['clean', 'blunt', 'fract', 'double', 'debris']


def run_scan(args):
    sid, gate = args
    d = np.load(C / f'{sid}.npz')
    t = np.asarray(d['trace']); r = np.asarray(d['retrace'])
    pix = float(d['pixel_size_nm'])
    s = T11Stream(pix, gate_spread=gate)
    out = np.array([s.update(t[y], r[y]) for y in range(t.shape[0])], dtype=float)
    return dict(sid=sid, ratio=out, spread=np.nan if s.spread is None else s.spread,
                gated=bool(s.gated), cls=int(d['degradation_class']), on=int(d['onset_line']),
                pix=pix, cat=str(d['sample_category']))


def first_above(ratio, lev):
    x = np.nan_to_num(ratio, nan=0.0)
    return int(np.argmax(x > lev)) if (x > lev).any() else -1


def verify(ids):
    for sid in ids:
        res = run_scan((sid, np.inf))
        ratio = res['ratio']
        if res['gated']:
            print(f"{sid} c{res['cls']}: no baseline / gated (spread {res['spread']:.2f})"); continue
        rm = np.nanmax(ratio) if np.isfinite(ratio).any() else np.nan
        f = [first_above(ratio, lev) for lev in (1.4, 1.6, 2.0)]
        print(f"{sid} c{res['cls']} {res['pix']:.0f}nm on{res['on']:4d} | gate: spread {res['spread']:.2f} "
              f"| max ratio {rm:.2f} | first >1.4/1.6/2.0: {f[0]}/{f[1]}/{f[2]}", flush=True)


def worst_clean(rows, gated_ok, label):
    cl = [(np.nanmax(np.where(np.arange(1024) >= 103, x['ratio'], np.nan))
           if np.isfinite(x['ratio'][103:]).any() else np.nan, x)
          for x in rows if x['cls'] == 0 and (gated_ok or not x['gated'])]
    cl = [c for c in cl if np.isfinite(c[0])]
    cl.sort(key=lambda c: -c[0])
    print(f"\n(2) clean scans {label}: {len(cl)} with a defined ratio; worst max ratio (lines >= 103):")
    for v, x in cl[:6]:
        print(f"    {x['sid']:15s} {x['cat']:28s} {x['pix']:.0f}nm spread {x['spread']:.2f}  max {v:.3f}")
    if len(cl) >= 3:
        print(f"    3rd highest = {cl[2][0]:.3f}  (tau-like level for this signal alone)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', nargs='+')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--gate', type=float, default=2.5)
    a = ap.parse_args()
    if a.verify:
        verify(a.verify); return

    ids = [e['scan_id'] for e in json.loads((C / 'index.json').read_text())]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run_scan, [(s, a.gate) for s in ids], chunksize=4))
    dt = time.time() - t0
    np.savez_compressed(ROOT / 'cache' / 'alarm_t11.npz', ids=np.array(ids),
                        t11=np.stack([x['ratio'] for x in rows]),
                        spread=np.array([x['spread'] for x in rows]),
                        gated=np.array([x['gated'] for x in rows]))
    print(f"{len(rows)} scans in {dt:.1f} s with {a.workers} workers (gate {a.gate}) -> cache/alarm_t11.npz")

    # (1) gate pass counts
    tab = defaultdict(lambda: [[0, 0] for _ in range(5)])
    for x in rows:
        tab[x['cat']][x['cls']][0 if not x['gated'] else 1] += 1
    print("\n(1) gate PASS/total by sample_category x class (" + " ".join(CLS) + ")")
    tp = tt = 0
    for cat in sorted(tab):
        cells = tab[cat]
        p = sum(c[0] for c in cells); n = sum(c[0] + c[1] for c in cells); tp += p; tt += n
        print(f"    {cat:28s} " + "  ".join(f"{c[0]:2d}/{c[0]+c[1]:<2d}" for c in cells) + f"   | {p}/{n}")
    byc = [[sum(tab[k][c][0] for k in tab), sum(sum(tab[k][c]) for k in tab)] for c in range(5)]
    print(f"    {'ALL':28s} " + "  ".join(f"{p:2d}/{n:<2d}" for p, n in byc) + f"   | {tp}/{tt}")

    worst_clean(rows, False, "PASSING the gate")

    # (3) damaged catches among gate-passers
    print("\n(3) damaged scans passing the gate: first line ratio > level, relative to onset")
    for lev in (1.3, 1.5):
        print(f"  level {lev}:")
        for c in range(1, 5):
            dm = [x for x in rows if x['cls'] == c and not x['gated']]
            v = pr = ms = 0; lat = []
            for x in dm:
                f = first_above(x['ratio'], lev)
                if f < 0: ms += 1
                elif f < x['on']: pr += 1
                else: v += 1; lat.append(f - x['on'])
            ls = f"median latency {np.median(lat):.0f}" if lat else ""
            print(f"    {CLS[c]:7s} n={len(dm):2d}  valid {v:2d}  premature {pr:2d}  never {ms:2d}  {ls}")

    # (2) without gate, for comparison (rerun clean scans with gate off)
    clean_ids = [x['sid'] for x in rows if x['cls'] == 0]
    with ProcessPoolExecutor(a.workers) as ex:
        nog = list(ex.map(run_scan, [(s, np.inf) for s in clean_ids], chunksize=2))
    worst_clean(nog, False, "with NO gate")


if __name__ == '__main__':
    main()
