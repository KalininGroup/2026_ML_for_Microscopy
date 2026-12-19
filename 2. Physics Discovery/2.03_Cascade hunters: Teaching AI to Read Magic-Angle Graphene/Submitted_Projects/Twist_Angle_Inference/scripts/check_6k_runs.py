"""Upgraded Step D (D-038): 6 K solver runs vs the shipped 11.6 K cascades.

Prints missing points, raw pinned windows with reset brackets, and a Baseline-style 2D check
against wong2020/fig1c. Needs the gitignored solver output in runs/ (docs/worklog_d.md section 7).
Run from anywhere:  ./.venv/bin/python scripts/check_6k_runs.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_DIRS = ("th1.06_eps6_T6", "th1.06_w0.7_eps4_T6")
_missing = [d for d in RUN_DIRS if not (ROOT / "runs" / d).is_dir()]
if _missing:
    print(f"check_6k_runs: no solver output for {', '.join(_missing)} under {ROOT / 'runs'}.\n"
          "runs/ is gitignored; produce it with worklog_d.md section 7 (Steps A-C). Nothing to check.")
    sys.exit(0)

import numpy as np
import cascade_hunters as ch
from cascade_hunters._pseudoexp import TheoryCascade, make_pseudo, nuisance_off, Grid
from cascade_hunters.baseline import Baseline, prep, DV, STEP
from ch_team.realdata import pinned_windows, by_interval

RUNS = [("runs/" + RUN_DIRS[0], "th1.06_xi10_eps6"),          # labels relative to ROOT
        ("runs/" + RUN_DIRS[1], "th1.06_w0.7_xi10_eps4")]
THRS = (3.0, 4.0, 5.0)
EXPECTED = np.round(np.arange(0, 3.8001, 0.1), 2)


def fmt(win):
    if win is None:
        return "MISSING"
    c = " censored" if win["censored"] else ""
    return f"[{win['start']:.2f}, {win['reset']:.2f}] w={win['width']:.2f}{c}"


def bracket(nu, w, A, thr):
    """Reset bracket per window: (last pinned nu, first unpinned nu) - the true reset lies inside."""
    sel = np.abs(w) <= 60
    pin = np.abs(w[sel][np.argmax(A[:, sel], axis=1)]) < thr
    out = []
    for i in range(len(nu) - 1):
        if pin[i] and not pin[i + 1]:
            out.append((round(float(nu[i]), 2), round(float(nu[i + 1]), 2)))
    return out


print("=" * 100, "\n1. MISSING / UNCONVERGED nu (expected 0.0..3.8 step 0.1)")
loaded = {}
for run, shipped in RUNS:
    t6 = TheoryCascade.load(str(ROOT / run))
    t11 = ch.load_theory(shipped, mirror=False)
    loaded[run] = (t6, t11)
    have = set(np.round(t6.nu, 2))
    miss = [float(x) for x in EXPECTED if x not in have]
    print(f"\n{run}: {len(t6.nu)}/39 converged, max gap {t6.meta['max_dnu']:.2f}, T={t6.meta['T']}")
    print("  missing nu:", miss)
    edges = []
    for thr in THRS:
        for lab, c in (("6K", t6), ("11.6K", t11)):
            for win in pinned_windows(c.nu, c.w, c.Af + c.Ac, thr=thr):
                edges += [(lab, thr, "start", win["start"]), (lab, thr, "reset", win["reset"])]
    for m in miss:
        near = sorted({f"{lab}@{thr:g}meV {kind} {v:.2f}" for lab, thr, kind, v in edges
                       if abs(v - m) <= 0.15 + 1e-9})
        print(f"  nu={m:.1f}: {'FLAG near ' + '; '.join(near) if near else 'not near any window edge'}")

print("\n" + "=" * 100, "\n2. RAW pinned_windows() and per-interval view, k = 0..3 (no keys skipped)")
for run, shipped in RUNS:
    t6, t11 = loaded[run]
    print(f"\n{run}  vs  {shipped} (11.6 K)")
    for thr in THRS:
        print(f"  thr = {thr:g} meV")
        for lab, c in (("6K   ", t6), ("11.6K", t11)):
            raw = pinned_windows(c.nu, c.w, c.Af + c.Ac, thr=thr)
            print(f"    RAW {lab}:", "; ".join(fmt(x) for x in raw) or "(none)")
            print(f"    reset brackets {lab}:", bracket(c.nu, c.w, c.Af + c.Ac, thr))
        a = by_interval(pinned_windows(t6.nu, t6.w, t6.Af + t6.Ac, thr=thr))
        b = by_interval(pinned_windows(t11.nu, t11.w, t11.Af + t11.Ac, thr=thr))
        for k in (0, 1, 2, 3):
            A_, B_ = a.get(k), b.get(k)
            dw = dr = "n/a"
            if A_ and B_:
                dw = f"{A_['width'] - B_['width']:+.2f}"
                dr = ("censored" if A_["censored"] or B_["censored"]
                      else f"{A_['reset'] - B_['reset']:+.2f}")
            print(f"    k={k}: 6K {fmt(A_):34s} | 11.6K {fmt(B_):34s} | dwidth {dw} dreset {dr}")

print("\n" + "=" * 100, "\n3. STRETCH GOAL: does 6 K move theory closer to wong2020 fig1c? (Baseline correlation)")
GAP = 0.31                                      # 6 K runs have 0.4 holes and stop at 3.6-3.7


def render(c, gap, base):
    pe = make_pseudo(c, nuisance_off(), Grid(base.bias, DV * base.nu_fine), max_nu_gap=gap,
                     clip_gate=False, noise=False)
    return prep(pe["didv"], base.bias)


casc = {}
for run, shipped in RUNS:
    t6, _ = loaded[run]
    assert np.allclose(t6.w, -t6.w[::-1]), f"{run}: w grid not symmetric, cannot mirror"
    m6 = ch.io.mirrored(t6)
    t11m = ch.load_theory(shipped, mirror=True)
    keep = np.isin(np.round(np.abs(t11m.nu), 2), np.round(t6.nu, 2))
    holes = TheoryCascade(t11m.w, t11m.nu[keep], t11m.Af[keep], t11m.Ac[keep], dict(t11m.meta))
    tag = run.split("/")[-1]
    casc[f"{tag} [6K]"] = m6
    casc[f"{shipped} [11.6K, same holes]"] = holes
    print(f"  mirrored {tag}: nu {m6.nu.min():.1f}..{m6.nu.max():.1f}, {len(m6.nu)} points (w symmetric: ok)")

for panel in ("fig1c_low_res", "fig1c_high_res"):
    e = ch.load_experiment("wong2020", panel)
    base = Baseline(bias=np.asarray(e["bias"], float))
    nu_fine = base.nu_fine
    extra = {n: render(c, GAP, base) for n, c in casc.items()}
    nu_real = ch.io.gate_to_nu(e["gate"], e["panel_meta"])
    for axis, gate in (("pinned (author calibration)", DV * nu_real), ("nominal 9.5 V/nu", e["gate"])):
        sc = base.scores(e["didv"], gate)
        X = prep(e["didv"], base.bias); x = (X - X.mean()).ravel()
        idx = np.clip(np.round((np.asarray(gate) / DV + 4) / STEP).astype(int), 0, len(nu_fine) - 1)
        for n, C in extra.items():
            y = C[:, idx]; y = (y - y.mean()).ravel()
            sc[n] = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
        ranked = sorted(sc, key=sc.get, reverse=True)
        print(f"\n  wong2020/{panel}, axis = {axis}; best shipped: {ranked[0]} r={sc[ranked[0]]:.4f}")
        for run, shipped in RUNS:
            tag = run.split("/")[-1]
            r6, r11, r11h = sc[f"{tag} [6K]"], sc[shipped], sc[f"{shipped} [11.6K, same holes]"]
            print(f"    {tag:24s} r6K={r6:.4f} (rank {ranked.index(f'{tag} [6K]') + 1}/{len(sc)})"
                  f" | r11.6K={r11:.4f} (rank {ranked.index(shipped) + 1})"
                  f" | r11.6K same holes={r11h:.4f} | 6K - 11.6K(holes) = {r6 - r11h:+.4f}")
