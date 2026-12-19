"""Cheap entry point: re-score dev CSVs with the official score.py, check ids/grid membership,
build predictions/predictions_all_300.csv, and (optional arg 'cnn') re-run the CNN from weights/ on dev+test."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common, csv, json, numpy as np, cascade_hunters as ch
from cascade_hunters import score as S
P = common.SOL + "/predictions"; out = {}
A = ch.dev_answers()
for name in ["submission_dev", "templatefit_dev", "baseline_dev"]:
    r = S.score(S._read(f"{P}/{name}.csv"), A); out[name] = r["overall"]; print(name, "official overall =", r["overall"])
grid = {(round(r["theta"], 3), round(r["eps"], 3), round(r["w0w1"], 3)) for r in ch.theory_index()}
lev = {i: a.get("level", "") for i, a in A.items()}
rows = []
for split, fn in [("dev", "submission_dev"), ("test", "submission_test")]:
    R = list(csv.DictReader(open(f"{P}/{fn}.csv"))); ids = list(ch.pseudo_ids(split))
    ok_ids = sorted(r["id"] for r in R) == sorted(ids)
    ok_grid = all((round(float(r["theta"]), 3), round(float(r["eps"]), 3), round(float(r["w0w1"]), 3)) in grid for r in R)
    out[split] = dict(rows=len(R), ids_match=ok_ids, all_on_grid=ok_grid, n_grid=len(grid)); print(split, out[split])
    for r in R: rows.append(dict(r, split=split, level=lev.get(r["id"], "") if split == "dev" else ""))
with open(f"{P}/predictions_all_300.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("predictions_all_300.csv rows:", len(rows))
if "cnn" in sys.argv:
    import predict as PR
    ms = PR.load_models()
    for split, fn in [("dev", "submission_dev"), ("test", "submission_test")]:
        ids, X = PR.load_split(split); new = PR.decide(PR.posterior(ms, X), "map")
        old = list(csv.DictReader(open(f"{P}/{fn}.csv")))
        assert [o["id"] for o in old] == list(ids) and len(old) == len(new), "id order mismatch"
        same_pt = sum(float(o["theta"]) == n["theta"] and float(o["eps"]) == n["eps"] and float(o["w0w1"]) == n["w0w1"] for o, n in zip(old, new))
        same_sig = sum(abs(float(o["theta_sigma"]) - n["theta_sigma"]) < 1e-3 and abs(float(o["eps_sigma"]) - n["eps_sigma"]) < 2e-3 for o, n in zip(old, new))
        out[f"cnn_rerun_{split}"] = dict(n=len(old), same_grid_point=same_pt, same_sigma_within_rounding=same_sig); print(split, out[f"cnn_rerun_{split}"])
json.dump(out, open(common.SOL + "/results/quick_check.json", "w"), indent=1, default=int)
