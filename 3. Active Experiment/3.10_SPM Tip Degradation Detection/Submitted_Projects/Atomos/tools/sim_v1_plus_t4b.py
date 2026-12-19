"""Offline test: does adding T4b (weaker-partner rate) to TeamDetector v1's alarm help?

Uses saved per-line outputs only (no scan is re-processed):
  v1:  runs/v1_{train,val}/*.npz  p_deg -> evidence E_v1 = p / (1 - p)
  T4b: cache/t4b_lines.npz (tools/run_t4b_t5c_all.py), causal rise over the last
       N lines minus the lines 0-96 rate; nan (too few strong peaks) -> 0
Combination = what detector.py does with one more signal:
  E = max(E_v1, w * T4b / norm), norm = 90th pct of T4b's max on clean TRAIN scans
  p = E / (E + 1), 0 before line 103.
Scored with the official rules via offline_eval.evaluate (tau from all 40 clean).
Variant + weight chosen on TRAIN mean latency; VAL reported for that choice.
class_probs = v1's (placeholder), so macro-F1 is unchanged by design.

Usage: python tools/sim_v1_plus_t4b.py
"""
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import offline_eval as oe  # noqa: E402

FIRST = 103
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def main():
    v1 = oe.load_official(str(ROOT / "runs" / "v1"))
    L = np.load(ROOT / "cache" / "t4b_lines.npz")
    ids = [str(s) for s in L["ids"]]
    info = {r["scan_id"]: r for r in csv.DictReader(open(ROOT / "cache" / "t4b_t5c_all.csv"))}
    index = {e["scan_id"]: e for e in oe.load_index()}
    no_base = {s for s in ids if info[s]["t4b_before"] in ("", "nan")}

    e_v1 = {}
    for s, (p, _) in v1.items():
        p = np.clip(p, 0, 1 - 1e-12); e_v1[s] = p / (1 - p)

    variants = {}
    for N in (30, 60):
        for silent in (False, True):
            R = {}
            for i, s in enumerate(ids):
                r = np.nan_to_num(L[f"rise{N}"][i], nan=0.0).clip(min=0)
                if silent and s in no_base:
                    r = np.zeros_like(r)
                r[:FIRST] = 0
                R[s] = r
            clean_tr = [R[s][FIRST:].max() for s in ids
                        if index[s]["degradation_class"] == 0 and index[s]["split"] == "train"]
            norm = max(float(np.percentile(clean_tr, 90)), 1e-6)
            variants[(N, silent)] = (R, norm)

    def score(R, norm, w):
        preds = {}
        for s, (p, final) in v1.items():
            E = np.maximum(e_v1[s], w * R[s] / norm)
            pp = E / (E + 1); pp[:FIRST] = 0
            preds[s] = (pp, final)
        out = {}
        for split in ("train", "val"):
            res = oe.evaluate(preds, split); rep = res["report"]
            dbl = sum(1 for r in rep["per_scan"] if r["degradation_class"] == 3 and r["outcome"] == "valid")
            out[split] = dict(mean=rep["latency_lines"]["mean"], median=rep["latency_lines"]["median"],
                              **rep["trigger_outcomes_degraded"], dbl=dbl)
            out["tau"] = res["tau"]
            out["top_clean"] = [(c["scan_id"].replace("scan_", ""), round(c["peak"], 3)) for c in res["clean_peaks"][:3]]
        return out

    print(f"{'N':>3s} {'silent':>6s} {'w':>5s} {'tau':>7s} | {'train mean/med':>15s} {'v/p/m':>9s} dbl"
          f" | {'val mean/med':>13s} {'v/p/m':>9s} dbl | clean scans setting tau")
    rows = []
    for (N, silent), (R, norm) in variants.items():
        for w in WEIGHTS:
            o = score(R, norm, w); rows.append(((N, silent, w), o))
            t, v = o["train"], o["val"]
            print(f"{N:3d} {str(silent):>6s} {w:5.2f} {o['tau']:7.4f} | {t['mean']:7.1f}/{t['median']:6.1f} "
                  f"{t['valid']:3d}/{t['premature']}/{t['missed']:<3d} {t['dbl']:2d} | {v['mean']:6.1f}/{v['median']:5.1f} "
                  f"{v['valid']:3d}/{v['premature']}/{v['missed']:<3d} {v['dbl']:2d} | {o['top_clean']}")
        print()
    base = rows[0][1]
    best = min(rows, key=lambda r: r[1]["train"]["mean"])
    (N, silent, w), o = best
    print(f"v1 alone:            train mean {base['train']['mean']:.1f}  val mean {base['val']['mean']:.1f} / median {base['val']['median']:.1f}"
          f"  val v/p/m {base['val']['valid']}/{base['val']['premature']}/{base['val']['missed']}")
    print(f"best on TRAIN: N={N} silent={silent} w={w}: train mean {o['train']['mean']:.1f}  val mean {o['val']['mean']:.1f} / "
          f"median {o['val']['median']:.1f}  val v/p/m {o['val']['valid']}/{o['val']['premature']}/{o['val']['missed']}  "
          f"val double {o['val']['dbl']}  tau {o['tau']:.4f}")
    json.dump({"choice": {"N": N, "silent": silent, "w": w}, "result": o, "v1": base},
              open(ROOT / "cache" / "sim_v1_plus_t4b.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
