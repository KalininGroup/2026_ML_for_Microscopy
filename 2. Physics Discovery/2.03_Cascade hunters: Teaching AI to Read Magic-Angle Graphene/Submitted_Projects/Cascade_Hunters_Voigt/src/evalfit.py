"""Method B on the dev split: physics template fit (fit.py) -> best-correlated grid cascade. Scored with score.py."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__)))=="_checks" else os.path.dirname(os.path.abspath(__file__)))
import common, csv, json, numpy as np, cascade_hunters as ch
from cascade_hunters import score as S
from fit import Library, fit_map
lib = Library(); idx = {r["name"]: r for r in ch.theory_index()}; rows = []; corrs = {}
for pid in ch.pseudo_ids("dev"):
    pe = ch.load_pseudo(pid, "dev"); b = fit_map(lib, pe["didv"], pe["bias"], pe["gate"] / 9.5, n_rand=256, n_ref=2)
    i = int(np.argmax(b["corr"])); r = idx[b["names"][i]]; corrs[pid] = b["corr"].tolist()
    rows.append(dict(id=pid, theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"])); print(pid, b["names"][i], flush=True)
path = f"{common.SOL}/predictions/templatefit_dev.csv"
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "theta", "eps", "w0w1"]); w.writeheader(); w.writerows(rows)
res = S.score(S._read(path), ch.dev_answers()); print(S.report(res))
json.dump(dict(score=res, names=lib.names, corr=corrs), open(f"{common.SOL}/predictions/templatefit_dev_score.json", "w"), indent=1, default=float)
