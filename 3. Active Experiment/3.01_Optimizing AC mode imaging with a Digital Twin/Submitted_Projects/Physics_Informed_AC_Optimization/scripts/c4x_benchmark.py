"""Challenge 4 live benchmark (resumable; never overwrites; errors kept as .error.txt).

One "matched" run = one preparation + one shared initial tuning (afmac/c4x/init.py), then
several 32-line final frames from identical starting settings, in a randomized order:
  opfix30  init's A0 and r, gain fixed at the twin default 30   (Experiment 2)
  fixed    init's A0, r and gain, held                          (Experiment 3)
  B, C, D  the same start with adaptive control                 (Experiments 4-6)
  *_low    the controller started at 0.3 x the tuned gain       (recovery test)
  *_rate   the scan rate doubles from line 12                   (disturbance test, labelled)
Algorithm A (challenges.self_tuning_feedback, unchanged) and the twin defaults are separate runs.

Sets
  smoke   dev c04 flat, c03 blazed, c01 lamellar, c06 stiff/soft: matched fixed, B, C, D
  dev     dev c00, c02, c05, c07: matched opfix30, fixed, B, C, D  (A and default: results/bench)
  val     the 8 validation conditions of C2/C3 (never used by C4 development): A, default, matched x5
  blind   seed 1618, drawn after the C4 algorithms are frozen: one condition per profile family,
          the last on AC160, initial scan rate drawn from {0.5, 1, 2} Hz: A, default, matched x5
  repeat  dev c04, c03, c06 once more: A, matched fixed, B, D
  dynamic dev c01, c06 and val v00: matched fixed/B/D _low and _rate

    py -3.14 scripts/c4x_benchmark.py --set smoke [--dry-run]
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "results" / "c4x"
SECONDS = dict(A=190, default=100, final=90, init=60)
FINALS = {"smoke": ["fixed", "B", "C", "D"], "dev": ["opfix30", "fixed", "B", "C", "D"],
          "val": ["opfix30", "fixed", "B", "C", "D"], "blind": ["opfix30", "fixed", "B", "C", "D"],
          "repeat": ["fixed", "B", "D"],
          "dynamic": ["fixed_low", "B_low", "D_low", "fixed_rate", "B_rate", "D_rate"],
          "dynamic2": ["B_low", "D2_low", "fixed_low"]}      # D2 check (added after the dynamic set)
EXTRA = {"smoke": [], "dev": [], "val": ["A", "default"], "blind": ["A", "default"], "repeat": ["A"], "dynamic": [], "dynamic2": []}


def conditions(which):
    import benchmark as bm
    import c2x_benchmark as c2
    dev = [dict(c, probe="AC240", scan_rate=1.0) for c in bm.conditions(8)]
    pick = lambda conds, pre: [c for c in conds if c["name"][:3] in pre]   # noqa: E731
    if which == "smoke":
        return pick(dev, ("c04", "c03", "c01", "c06"))
    if which == "dev":
        return pick(dev, ("c00", "c02", "c05", "c07"))
    if which == "repeat":
        return pick(dev, ("c04", "c03", "c06"))
    if which == "val":
        return c2.conditions("val")
    if which == "dynamic":
        return pick(dev, ("c01", "c06")) + pick(c2.conditions("val"), ("v00",))
    if which == "dynamic2":
        return pick(dev, ("c01",))
    if which == "blind":
        rng = np.random.default_rng(1618)
        out = []
        for i, prof in enumerate(bm.PROFILES):
            p = {"profile": prof, "depth": float(np.round(np.exp(rng.uniform(np.log(3e-9), np.log(60e-9))), 11)),
                 "roughness_rms": float(np.round(rng.uniform(0.1e-9, 1.5e-9), 12)),
                 "tip_radius": float(np.round(np.exp(rng.uniform(np.log(4e-9), np.log(60e-9))), 11))}
            E = float(np.exp(rng.uniform(np.log(0.5e9), np.log(150e9))))
            if prof == "stiff/soft":
                p.update(E_high=float(np.round(E, -6)), E_low=float(np.round(E * rng.uniform(0.03, 0.3), -5)))
            else:
                p["E_sample"] = float(np.round(E, -6))
            rate = float(rng.choice([0.5, 1.0, 2.0]))
            out.append(dict(name=f"z{i:02d}_{prof.replace('/', '')}", params=p, scan_rate=rate,
                            probe="AC160" if i == len(bm.PROFILES) - 1 else "AC240"))
        return out
    raise ValueError(which)


def planned(which, tag=""):
    out = []
    for c in conditions(which):
        for e in EXTRA[which]:
            out.append((c, e, OUT / which / f"{c['name']}_{e}{tag}.json"))
        out.append((c, "M", OUT / which / f"{c['name']}_M{tag}.json"))
    return out


def run_one(twin, cond, kind, which, seed):
    import c2x_benchmark as c2
    from afmac import challenges as ch, core
    from afmac.c4x import runner
    c2.setup(twin, cond)
    if kind == "default":
        res = ch.twin_defaults_image(twin)
        res["score"] = core.image_score(res)
    elif kind == "A":
        res = runner.run_a(twin)
        res["score"] = core.image_score(res)
    else:
        res = runner.run_matched(twin, FINALS[which], score_channels=True, order_seed=seed)
        for v, r in res["finals"].items():
            r["score"] = core.image_score(r)
    res["condition"] = cond
    return res


def main():
    import c2x_benchmark as c2
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="smoke", choices=list(FINALS))
    ap.add_argument("--only", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    todo = []
    for c, k, p in planned(a.set, a.tag):          # a crashed run is kept (.error.txt) and retried as _r1
        err = p.with_name(p.stem + ".error.txt")
        if err.exists():
            p = p.with_name(p.stem + "_r1.json")
        if not p.exists():
            todo.append((c, k, p))
    if a.only:
        todo = [t for t in todo if t[0]["name"][:3] in a.only.split(",")]
    est = sum(SECONDS["init"] + SECONDS["final"] * len(FINALS[a.set]) if k == "M" else SECONDS[k] for _, k, _ in todo)
    print(f"{a.set}: {len(todo)} runs ({sum(len(FINALS[a.set]) for _, k, _ in todo if k == 'M')} final frames), "
          f"about {est/60:.0f} min of twin time")
    for c, k, p in todo:
        print(f"  {p.name:36s} {c['probe']} {c['params']['profile']:11s} rate {c['scan_rate']}")
    if a.dry_run or not todo:
        return
    from afmac import core
    from afmac.client import SmartAFM
    twin = SmartAFM()
    (OUT / a.set).mkdir(parents=True, exist_ok=True)
    for i, (c, k, p) in enumerate(todo):
        if p.exists():
            continue
        try:
            idle = c2.wait_idle(twin)
        except Exception:  # noqa: BLE001  (network): wait and retry once
            time.sleep(60)
            idle = c2.wait_idle(twin)
        if not idle:
            print(f"=== {p.name}: skipped, the twin is busy with a run this script did not start", flush=True)
            (OUT / a.set / f"{p.stem}.error.txt").write_text("skipped: twin busy with another run\n", encoding="utf8")
            continue
        t0 = time.time()
        print(f"=== {p.name}", flush=True)
        try:
            res = run_one(twin, c, k, a.set, seed=1000 + i)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            (OUT / a.set / f"{p.stem}.error.txt").write_text(traceback.format_exc(), encoding="utf8")
            continue
        core.save(res, p)
        if k == "M":
            ch_ = res["choice"]
            print(f"    init A0 {ch_['A0']*1e9:.1f} nm r {ch_['r']:.2f} gain {ch_['gain']:.1f} (ok {ch_['gain_ok']:.1f}, "
                  f"{ch_['stop']}), {res['timing']['tuning_lines']} lines, tuning peak {res['timing']['tuning_fmax_nN']:.1f} nN",
                  flush=True)
            for v in res["order"]:
                s = res["finals"][v]["score"]
                log = res["finals"][v].get("control", [])
                ch_n = sum(e["decision"] != "hold" for e in log)
                gs = [e["gain_next"] for e in log]
                print(f"    {v:10s} fb {s['feedback_err_nm']:.3f} topo {s['topo_err_nm']:.3f} tr {s['trace_retrace_nm']:.3f} "
                      f"peak {s['fmax_nN']:.1f} f99 {s['f99_nN']:.2f} nN  changes {ch_n} gain {gs[0] if gs else 0:.1f}->"
                      f"{gs[-1] if gs else 0:.1f}", flush=True)
        else:
            s = res["score"]
            print(f"    fb {s['feedback_err_nm']:.3f} topo {s['topo_err_nm']:.3f} tr {s['trace_retrace_nm']:.3f} "
                  f"peak {s['fmax_nN']:.1f} f99 {s['f99_nN']:.2f} nN", flush=True)
        print(f"    {time.time()-t0:.0f} s wall", flush=True)


if __name__ == "__main__":
    main()
