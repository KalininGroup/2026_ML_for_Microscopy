"""One table for all runs, leaderboard metrics first.
Reads <run>_lb.json (eval_cdvae.py) and <run>_scores.json (evaluate.py) next to each <run>.jsonl.
Usage: python summarize.py label=path/to/run.jsonl ...
"""
import json, sys
import numpy as np

hdr = ("| Method | Leaderboard RMSE (rebuild.py) | Matched | CDVAE match rate | CDVAE RMS | Notebook RMS (anonymous) "
       "| Strict match | RMSD (Å) | MAE a / b / c (Å) | MAE γ (°) |")
print(hdr); print("|---" * 10 + "|")
for arg in sys.argv[1:]:
    label, path = arg.rsplit("=", 1)
    base = path[: -len(".jsonl")]
    lb = json.load(open(base + "_lb.json"))
    sc = json.load(open(base + "_scores.json"))
    m = lambda k: np.nanmean([d[k] for d in sc])
    print(f"| {label} | {lb['rebuild_rmse']:.4f} | {lb['rebuild_matched']:.1%} | {lb['cdvae_match_rate']:.1%} | "
          f"{lb['cdvae_rms']:.4f} | {lb['notebook_rms']:.4f} | {m('match_strict'):.1%} | {m('rmsd_A'):.3f} | "
          f"{m('err_a'):.2f} / {m('err_b'):.2f} / {m('err_c'):.2f} | {m('err_gamma'):.2f} |")
