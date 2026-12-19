"""The kit's untrained searches and the intervals over fields. After scripts/line_search.sh:
python line_search.py            reads the kit's result of every start, writes results/line_search_by_field.csv and results/intervals.json
python line_search.py intervals  only the intervals, from the two files by field (no kit needed)"""
import csv, glob, json, sys
import numpy as np
KIT = "../../ext/SEM-FASTGym/outputs/baselines/methods/"
OUT = "results/line_search_by_field.csv"

if len(sys.argv) == 1:
    rows = {}
    for m, s in (("quadratic_line_search", "line"), ("hill_climb", "climb")):
        runs = [r for f in sorted(glob.glob(KIT + m + "/fold*/eval_val_final.csv")) for r in csv.DictReader(open(f))]
        for k in range(1, 41):
            q = [r for r in runs if r["grid_id"] == f"vol_{k:02d}"]; mean = lambda f: round(float(np.mean([f(r) for r in q])), 4)
            rows.setdefault(k, {"field": k, "starts": len(q)}).update({
                s + "_exact": mean(lambda r: r["outcome"] == "success"), s + "_images": mean(lambda r: int(r["steps"])), s + "_different_images": mean(lambda r: int(r["frames"])),
                s + "_wrong_stop": mean(lambda r: r["outcome"] == "wrong_stop"), s + "_left": mean(lambda r: r["outcome"] == "left_area"),
                s + "_out_of_images": mean(lambda r: r["outcome"] == "truncated"), s + "_within_one": mean(lambda r: int(r["final_distance"]) <= 1)})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, rows[1], lineterminator="\n"); w.writeheader(); w.writerows(rows.values())

A, B = list(csv.DictReader(open("by_field.csv"))), list(csv.DictReader(open(OUT)))
n = np.array([int(r["starts"]) for r in B]); col = lambda R, k: np.array([float(r[k]) for r in R])
V = {"ours": col(A, "ours_exact"), "authors' agent": col(A, "rl_agent_exact"), "line search": col(B, "line_exact")}
I = {"ours": col(A, "ours_images"), "authors' agent": col(A, "rl_agent_images"), "line search": col(B, "line_images")}
draw = np.random.default_rng(0).integers(0, 40, (10000, 40))      # the 40 fields drawn again, the same ones for every method
avg = lambda v, d: (v[d] * n[d]).sum(-1) / n[d].sum(-1)
def ci(v): return [round(float(x), 3) for x in (avg(v, np.arange(40)), *np.percentile(avg(v, draw), [2.5, 97.5]))]
R = {"starts": int(n.sum()), "columns": ["mean over starts", "2.5 %", "97.5 %"], "exact": {k: ci(v) for k, v in V.items()}, "images": {k: ci(v) for k, v in I.items()}}
for a, b in (("ours", "line search"), ("ours", "authors' agent"), ("line search", "authors' agent")):
    R[f"{a} minus {b}"] = {"exact": ci(V[a] - V[b]), "images": ci(I[a] - I[b]), "fields higher / lower": [int((V[a] > V[b] + 1e-9).sum()), int((V[a] < V[b] - 1e-9).sum())]}
day = np.array([r["day"] for r in A]); days = np.unique(day); g = np.random.default_rng(1)      # stricter: fields of one day may share specimen and setting, so whole days are drawn
again = [np.concatenate([np.flatnonzero(day == k) for k in g.choice(days, len(days))]) for _ in range(10000)]
R["exact, whole days drawn again: 2.5 %, 97.5 %"] = {k: [round(float(x), 3) for x in np.percentile([avg(v, d) for d in again], [2.5, 97.5])]
    for k, v in (("ours minus line search", V["ours"] - V["line search"]), ("ours minus authors' agent", V["ours"] - V["authors' agent"]))}
R["line search, other columns"] = {k: ci(col(B, "line_" + k))[0] for k in ("different_images", "wrong_stop", "left", "out_of_images", "within_one")}
R["hill climb of the kit"] = {k: ci(col(B, "climb_" + k))[0] for k in ("exact", "images", "wrong_stop", "left", "out_of_images")}
R["line search on fields 16 and 17"] = [B[15]["line_exact"], B[16]["line_exact"]]
json.dump(R, open("results/intervals.json", "w"), indent=1)
for k, v in R.items(): print(k, v)
