"""Task 3 answers in the kit's CSV format (submissions/README.md): dataset, panel, theta, eps, w0w1 and sigmas, one row per real panel that was fitted.
Value: the best cascade of the whole-map fit (real.py), one blind number per panel, not corrected and not compared with the authors' angle.
Sigma: two measured errors added in squares. (1) Solver: how far the same fit misplaces the accurate reference (QMC) from its parameters. (2) Spread: root mean square distance from
the value of every other blind reading of that panel (parts of the map in real.json; each group of features, side and treatment of the bias in t3_features.json).
python submission_task3.py -> submission/submission_task3.csv, read back and checked (the kit has a checker for task 2 only)"""
import csv, json
import numpy as np
import cascade_hunters as ch
import t3

P = ("theta", "eps", "w0w1"); LABEL = {("wong2020", "fig1c_low_res"): ("Wong AA holes", "Wong AA electrons"), ("wong2020", "fig1c_high_res"): ("Wong AA holes, fine map",), ("oh2021", "fig1c"): ("Oh AA holes", "Oh AA electrons"),
    ("wong2020", "fig3a"): ("Wong AB holes (device B)", "Wong AB electrons (device B)"), ("choi2021natphys", "fig4a"): ("Choi AB holes", "Choi AB electrons")}
load = lambda n: json.load(open(t3.OUT / f"{n}.json")); R, F = load("real"), load("t3_features")["samples"]; point = lambda r: [r[k] for k in P]
qmc = np.array([point(r["fits"][0]) for r in load("t3_bias_fit") if r["source"].startswith("qmc2")]); solver = np.sqrt(((qmc - [t3.QMC_TRUE[k] for k in P]) ** 2).mean(0)); print("solver error (theta, eps, w0w1):", solver.round(3))
rows = []
for (ds, pan), labels in LABEL.items():
    best = {r["part"]: point(r["fits"][0]) for r in R if (r["ds"], r["panel"]) == (ds, pan)}; v = np.array(best.pop("all"))
    other = np.array(list(best.values()) + [f["best"] for l in labels for f in F[l]["fits"].values() if "best" in f]); spread = np.sqrt(((other - v) ** 2).mean(0)); s = np.hypot(solver, spread)
    print(ds, pan, v, "| spread of", len(other), "readings:", spread.round(3)); rows.append(dict(dataset=ds, panel=pan, **dict(zip(P, v.tolist())), **{f"{k}_sigma": f"{x:.2g}" for k, x in zip(P, s)}))
out = t3.OUT.parent / "submission/submission_task3.csv"
with open(out, "w", newline="") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
back = list(csv.DictReader(open(out))); assert list(back[0]) == ["dataset", "panel", *P, *[f"{k}_sigma" for k in P]]
for r in back:
    assert r["panel"] in ch.list_experiments()[r["dataset"]] and all(np.isfinite(float(r[k])) for k in P) and all(float(r[f"{k}_sigma"]) > 0 for k in P)
print("checked:", len(back), "rows"); print(open(out).read())
