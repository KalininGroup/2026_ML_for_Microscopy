"""Leaderboard-style metrics for task 2.8, with RMSD and MSE added.

Structure (jarvis_leaderboard rebuild.py, AtomGen "rmse"):
  pred/target -> jarvis POSCAR -> pymatgen; StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_dist
  RMSD_norm = mean normalized RMS displacement over matched pairs (this IS the leaderboard number);
  RMSD_A    = the same displacement in Angstrom (normalized value x (V/n)^(1/3) of the averaged primitive cell);
  matched   = share of the 352 test structures with a match.
Lattice (rebuild.py AtomGen *_a/_b/_c/_gamma benchmarks use MAE):
  MAE (leaderboard), plus MSE and RMSE over all parsed predictions.
Usage: python lb_metrics.py label=run.jsonl ...  -> markdown table on stdout, json next to each run.
"""
import json, sys, warnings
import numpy as np
sys.path.insert(0, "/scratch/ypz5502/hackathon_2.8/fewshot")
RUNS, sys.argv = sys.argv[1:], sys.argv[:1]      # eval_cdvae scores sys.argv[1:] on import; hide our args
from eval_cdvae import parse, poscar, to_pmg
from pymatgen.analysis.structure_matcher import StructureMatcher

warnings.filterwarnings("ignore")
matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)

def metrics(path):
    rms_n, rms_a, lat = [], [], {k: [] for k in ("a", "b", "c", "gamma")}
    rows = [json.loads(l) for l in open(path)]
    n_bad = 0
    for r in rows:
        try:
            t, p = parse(r["true"]), parse(r["pred"])
        except Exception:
            n_bad += 1; continue
        for k, (i, j) in {"a": (0, 0), "b": (0, 1), "c": (0, 2), "gamma": (1, 2)}.items():
            lat[k].append(p[i][j] - t[i][j])
        try:
            st, sp = to_pmg(poscar(*t)), to_pmg(poscar(*p))
            m = matcher.get_rms_dist(sp, st)
        except Exception:
            m = None
        if m is not None:
            rms_n.append(m[0])
            pt, pp = st.get_primitive_structure(), sp.get_primitive_structure()
            rms_a.append(m[0] * (((pt.volume + pp.volume) / 2) / len(pt)) ** (1 / 3))
    out = {"n": len(rows), "unparsed": n_bad, "matched": len(rms_n) / len(rows),
           "rmsd_norm": float(np.mean(rms_n)), "rmsd_A": float(np.mean(rms_a))}
    for k, e in lat.items():
        e = np.array(e)
        out[f"mae_{k}"], out[f"mse_{k}"], out[f"rmse_{k}"] = float(np.abs(e).mean()), float((e ** 2).mean()), float(np.sqrt((e ** 2).mean()))
    json.dump(out, open(path.replace(".jsonl", "_lbm.json"), "w"), indent=1)
    return out

print("| Method | Matched | RMSD (leaderboard, normalized) | RMSD (Å) | MAE a / b / c (Å) | MSE a / b / c (Å²) | MAE γ (°) | MSE γ (°²) |")
print("|---|---|---|---|---|---|---|---|")
for arg in RUNS:
    label, path = arg.rsplit("=", 1)
    m = metrics(path)
    print(f"| {label} | {m['matched']:.1%} | {m['rmsd_norm']:.4f} | {m['rmsd_A']:.3f} | "
          f"{m['mae_a']:.3f} / {m['mae_b']:.3f} / {m['mae_c']:.3f} | {m['mse_a']:.3f} / {m['mse_b']:.3f} / {m['mse_c']:.3f} | "
          f"{m['mae_gamma']:.2f} | {m['mse_gamma']:.1f} |" + (f" ({m['unparsed']} unparsed)" if m["unparsed"] else ""), flush=True)
