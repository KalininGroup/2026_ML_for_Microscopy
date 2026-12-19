"""Offline test of Eryn's extra alarm signals added to TeamDetector v1:
  T4c (team.alarm_t4c.T4cStream): parallel-partner rate rise (copies on fibres)
  T7  (team.alarm_t7.T7Stream):   grating edge shift in px, gated to gratings
Combination = what the detector would do: E = max(E_v1, w4 * max(T4c, 0), w7 * T7),
p = E / (E + 1), 0 before line 103 (E_v1 recovered from runs/v1_* p_deg).
Official rules via offline_eval.evaluate (tau from the 40 clean scans). Weights chosen
on TRAIN mean latency; VAL reported for that choice (and for every grid point).

Usage:
  python tools/sim_alarm_extras.py --compute [--workers 2]   # stream 200 scans -> cache/alarm_extras.npz
  python tools/sim_alarm_extras.py                          # score the grid
  python tools/sim_alarm_extras.py --t11 [--w4 6 --w7 3]    # add T11 (cache/alarm_t11.npz,
        tools/t11_gate_check.py): E += w11 * max(ratio - 1, 0), grid over w11
"""
import argparse, json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "tools"))
import offline_eval as oe  # noqa: E402

FIRST = 103
CACHE = ROOT / "cache" / "alarm_extras.npz"


def stream(sid):
    warnings.simplefilter("ignore", RuntimeWarning)
    from team.alarm_t4c import T4cStream
    from team.alarm_t7 import T7Stream
    d = np.load(ROOT / "cache" / "rows" / f"{sid}.npz")
    pix = float(d["pixel_size_nm"]); n = d["trace"].shape[0]
    a, b = T4cStream(pix), T7Stream(pix)
    t4, t7 = np.full(n, np.nan), np.full(n, np.nan)
    for y in range(n):
        rt, rr = d["trace"][y].copy(), d["retrace"][y].copy()
        rt.flags.writeable = False; rr.flags.writeable = False
        t4[y] = a.update(rt, rr); t7[y] = b.update(rt, rr)
    return sid, t4, t7, bool(b.is_grating)


def compute(workers):
    ids = [e["scan_id"] for e in oe.load_index()]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(stream, ids))
    np.savez(CACHE, ids=np.array([r[0] for r in res]), t4c=np.array([r[1] for r in res]),
             t7=np.array([r[2] for r in res]), grating=np.array([r[3] for r in res]))
    print(f"streamed {len(ids)} scans in {time.time() - t0:.0f} s -> {CACHE}")


def score():
    v1 = oe.load_official(str(ROOT / "runs" / "v1"))
    c = np.load(CACHE); ids = [str(s) for s in c["ids"]]
    T4 = {s: np.nan_to_num(c["t4c"][i], nan=0.0).clip(min=0) for i, s in enumerate(ids)}
    T7 = {s: np.nan_to_num(c["t7"][i], nan=0.0).clip(min=0) for i, s in enumerate(ids)}
    index = {e["scan_id"]: e for e in oe.load_index()}
    ev1 = {s: (lambda p: p / (1 - p))(np.clip(p, 0, 1 - 1e-12)) for s, (p, _) in v1.items()}

    clean = [s for s in ids if index[s]["degradation_class"] == 0]
    print("clean worst: T4c " + ", ".join(f"{s[5:]} {T4[s][FIRST:].max():.2f}" for s in
                                          sorted(clean, key=lambda s: -T4[s][FIRST:].max())[:4])
          + " | T7 " + ", ".join(f"{s[5:]} {T7[s][FIRST:].max():.2f}" for s in
                                 sorted(clean, key=lambda s: -T7[s][FIRST:].max())[:3]))
    print(f"v1 evidence at tau 0.6007 = {0.6007161 / (1 - 0.6007161):.2f}\n")

    def run(w4, w7):
        preds = {}
        for s, (p, final) in v1.items():
            E = np.maximum.reduce([ev1[s], w4 * T4[s], w7 * T7[s]])
            pp = E / (E + 1); pp[:FIRST] = 0
            preds[s] = (pp, final)
        out = {}
        for split in ("train", "val"):
            res = oe.evaluate(preds, split); rep = res["report"]
            dbl = sum(1 for r in rep["per_scan"] if r["degradation_class"] == 3 and r["outcome"] == "valid")
            out[split] = dict(mean=rep["latency_lines"]["mean"], median=rep["latency_lines"]["median"],
                              **rep["trigger_outcomes_degraded"], dbl=dbl)
            out["tau"] = res["tau"]
        return out

    rows = []
    print(f"{'w4':>5s} {'w7':>5s} {'tau':>7s} | {'train mean/med':>15s} {'v/p/m':>10s} dbl | {'val mean/med':>13s} {'v/p/m':>9s} dbl")
    for w4 in (0, 2, 4, 6, 8, 12, 16, 24):
        for w7 in (0, 1, 1.5, 2, 3, 5):
            o = run(w4, w7); rows.append(((w4, w7), o)); t, v = o["train"], o["val"]
            print(f"{w4:5g} {w7:5g} {o['tau']:7.4f} | {t['mean']:7.1f}/{t['median']:6.1f} {t['valid']:3d}/{t['premature']:2d}/{t['missed']:<3d} "
                  f"{t['dbl']:2d} | {v['mean']:6.1f}/{v['median']:5.1f} {v['valid']:3d}/{v['premature']}/{v['missed']:<3d} {v['dbl']:2d}")
    base = rows[0][1]
    (w4, w7), o = min(rows, key=lambda r: r[1]["train"]["mean"])
    print(f"\nv1 alone: train mean {base['train']['mean']:.1f} | val mean {base['val']['mean']:.1f} / median {base['val']['median']:.1f}")
    print(f"best on TRAIN: w4={w4} w7={w7}: train mean {o['train']['mean']:.1f} | val mean {o['val']['mean']:.1f} / "
          f"median {o['val']['median']:.1f}, v/p/m {o['val']['valid']}/{o['val']['premature']}/{o['val']['missed']}, "
          f"val double {o['val']['dbl']}, tau {o['tau']:.6f}")
    json.dump({"w4": w4, "w7": w7, "result": o, "v1": base}, open(ROOT / "cache" / "sim_alarm_extras.json", "w"),
              indent=1, default=str)


def score_t11(w4, w7):
    v1 = oe.load_official(str(ROOT / "runs" / "v1"))
    c = np.load(CACHE); ids = [str(s) for s in c["ids"]]
    T4 = {s: np.nan_to_num(c["t4c"][i], nan=0.0).clip(min=0) for i, s in enumerate(ids)}
    T7 = {s: np.nan_to_num(c["t7"][i], nan=0.0).clip(min=0) for i, s in enumerate(ids)}
    e = np.load(ROOT / "cache" / "alarm_t11.npz"); eids = [str(s) for s in e["ids"]]
    T11 = {s: (np.nan_to_num(e["t11"][i], nan=1.0) - 1).clip(min=0) for i, s in enumerate(eids)}
    index = {x["scan_id"]: x for x in oe.load_index()}
    ev1 = {s: (lambda p: p / (1 - p))(np.clip(p, 0, 1 - 1e-12)) for s, (p, _) in v1.items()}
    clean = [s for s in ids if index[s]["degradation_class"] == 0]
    print("clean worst T11 excess: " + ", ".join(f"{s[5:]} {T11[s][FIRST:].max():.2f}" for s in
                                                 sorted(clean, key=lambda s: -T11[s][FIRST:].max())[:5]))
    print(f"{'w11':>5s} {'tau':>7s} | {'train mean/med':>15s} {'v/p/m':>10s} | {'val mean/med':>13s} {'v/p/m':>9s}")
    rows = []
    for w11 in (0, 1, 2, 3, 4, 5, 6, 8):
        preds = {}
        for s, (p, final) in v1.items():
            E = np.maximum.reduce([ev1[s], w4 * T4[s], w7 * T7[s], w11 * T11[s]])
            pp = E / (E + 1); pp[:FIRST] = 0; preds[s] = (pp, final)
        o = {}
        for split in ("train", "val"):
            res = oe.evaluate(preds, split); rep = res["report"]
            o[split] = dict(mean=rep["latency_lines"]["mean"], median=rep["latency_lines"]["median"],
                            **rep["trigger_outcomes_degraded"]); o["tau"] = res["tau"]
        t, v = o["train"], o["val"]; rows.append((w11, o))
        print(f"{w11:5g} {o['tau']:7.4f} | {t['mean']:7.1f}/{t['median']:6.1f} {t['valid']:3d}/{t['premature']:2d}/{t['missed']:<3d} | "
              f"{v['mean']:6.1f}/{v['median']:5.1f} {v['valid']:3d}/{v['premature']}/{v['missed']:<3d}")
    w11, o = min(rows, key=lambda r: r[1]["train"]["mean"])
    print(f"best on TRAIN: w11={w11}: train {o['train']['mean']:.1f}, val {o['val']['mean']:.1f}, tau {o['tau']:.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--t11", action="store_true")
    ap.add_argument("--w4", type=float, default=6.0)
    ap.add_argument("--w7", type=float, default=3.0)
    a = ap.parse_args()
    if a.compute:
        compute(a.workers)
    elif a.t11:
        score_t11(a.w4, a.w7)
    else:
        score()
