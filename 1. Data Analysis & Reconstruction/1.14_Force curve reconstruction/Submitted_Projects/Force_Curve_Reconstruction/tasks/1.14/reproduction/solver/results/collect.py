"""How the files in results/ were made from the full research folder. A reader does not need to run this.
    python results/collect.py RESEARCH_FOLDER"""
import csv, json, pathlib, pickle, sys
import numpy as np
S = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(__file__).resolve().parent
r3 = lambda v: float(f"{float(v):.4g}")
dump = lambda name, o: (OUT / name).write_text(json.dumps(o, indent=1) + "\n")

# 1. final rows 75-99, scored once. "ours" = a/a1, "even" = b/b_even (a different model, evenly spaced points)
L = json.loads((S / "final/result_locked.json").read_text()); o = {}
for seg in ("Forward", "Backward"):
    for m in (8, 15, 38):
        o[f"{seg}|{m}"] = {n: {k: [r3(x) for x in v] for k, v in L[f"{seg}|{m}|{key}"].items() if k != "positions"}
                           for n, key in (("linear", "linear"), ("ours", "a/a1"), ("even", "b/b_even"))}
        o[f"{seg}|{m}"]["ours minus linear, median of paired differences [95 % range]"] = {k: [r3(x) for x in v[:3]] for k, v in L[f"{seg}|{m}|a/a1 - linear"].items()}
o["positions"] = {m: L[f"Forward|{m}|a/a1"]["positions"] for m in (8, 15, 38)}
o["note"] = "each metric is [median, 95th percentile] over 2,500 curves, % of each curve's range; trained on Forward rows 0-69"
dump("final_rows.json", o)

# 2. new material inside the first map: SIMPLE learned version (one Gaussian, even points). ours (a/a1) was not run here.
T = json.loads((S / "d/stress.json").read_text()); o = {}
for case in ("normal", "cluster 0->1", "cluster 1->0", *[f"cluster {c} +{n} full" for c in ("0->1", "1->0") for n in (10, 50, 200)]):
    q = T[f"15|{case}"]; o[case] = {"linear": {k: r3(q["lin"][k][0]) for k in ("rmse", "peak", "adhesion")},
                                  "simple_even": {k: r3(q["u"][k][0]) for k in ("rmse", "peak", "adhesion")},
                                  "simple_chosen": {k: r3(q["qr"][k][0]) for k in ("rmse", "peak", "adhesion")}}
o["note"] = "15 points, development rows. cluster 0 = low-adhesion material, 1 = high-adhesion. simple = one Gaussian, not the final method"
dump("new_material.json", o)

# 3. are 15 points enough for the measurement? SIMPLE learned version, even points
o = {}
for r in csv.DictReader(open(S / "c/results.csv")):
    if r["method"] in ("linear", "gauss-u") and r["points"] in ("8", "15", "25", "38"):
        o.setdefault(f"{r['method']}|{r['points']}", {})[r["measure"]] = {k: r3(r[k]) for k in ("bias", "scatter", "sc_rel", "r", "kappa", "kappa_FB") if r[k] not in ("", "nan", "None")}
o["note"] = "scatter in nN, aJ, N/m or GPa; sc_rel = scatter / repeat spread (Forward against Backward); kappa = agreement of the two-class map with the full-curve map; gauss-u = simple learned version, even points"
dump("measurements.json", o)

# 4. second dataset, 12 Bruker maps
C = [x for p in ("dev", "final") for x in pickle.load(open(S / f"e/out/ctrl_{p}.pkl", "rb"))]
B = [x for p in ("dev", "final") for x in pickle.load(open(S / f"e/out/b_{p}.pkl", "rb"))]
DEV = ["S0", "S2", "S5", "S10", "X0", "X1", "X2", "X5", "X10"]; FIN = ["S15", "X15", "X1b"]; Q = ("rmse", "peak", "adhesion", "work")
g = lambda R, q, **k: np.mean([x[q] for x in R if all(x[a] == b for a, b in k.items())]); o = {"maps": {}, "ratio_to_linear": {}}
for mp in DEV + FIN:
    for m in (13, 26, 64):
        d = {n: {q: r3(g(C, q, map=mp, m=m, n=50, method=x)) for q in Q} for n, x in (("linear", "linear"), ("learned_50", "mix"), *([("a1_50", "A1")] if m < 64 else []))}
        d["old_maps_only"] = {q: r3(g(B, q, map=mp, m=m, method="zero-newprobe")) for q in Q}; o["maps"][f"{mp}|{m}"] = d
for m in (13, 26, 64):
    for nm, ms in (("dev", DEV), ("final", FIN), ("all", DEV + FIN)):
        e = o["ratio_to_linear"][f"{m}|{nm}"] = {}
        for x in ("learned_50", "old_maps_only"):
            for q in ("rmse", "adhesion", "peak"):
                v = np.array([np.log(o["maps"][f"{p}|{m}"][x][q] / o["maps"][f"{p}|{m}"]["linear"][q]) for p in ms]); e[f"{x} {q}"] = [r3(np.exp(v.mean())), f"{int((v < 0).sum())}/{len(ms)} maps won"]
al = lambda x: max(x["flag_maha"], x["flag_loo"]) > .25; o["alarm"] = {}
for nm, ms in (("dev", DEV), ("final", FIN)):
    P = [x for x in B if x["map"] in ms and x["m"] < 64 and (x["method"].startswith("pair") or x["method"] in ("zero-newprobe", "zero-othermaps"))]
    bad = [x for x in P if x["d_rmse"] > 0]; ok = [x for x in P if x["d_rmse"] <= 0]
    o["alarm"][nm] = {"failures caught": f"{sum(map(al, bad))}/{len(bad)}", "false alarms": f"{sum(map(al, ok))}/{len(ok)}"}
o["note"] = "nN (work in aJ), medians over contact pixels, mean of 5 draws of the 50 curves. learned_50 = simple version (one Gaussian, even points) with 50 full curves of the new map; a1_50 = the final method on the same 50 curves"
dump("second_dataset.json", o); print(json.dumps(o["ratio_to_linear"], indent=1), o["alarm"])

# 5. constant force offset, DEVELOPMENT rows 0-69 only. A1 = the final method, W2 = its offset-safe version
o = {}
for m in (8, 15, 38):
    Z = np.load(S / f"f/offset_{m}.npz")
    for case in ("normal", "-50%", "-25%", "-10%", "-5%", "+5%", "+10%", "+25%", "+50%", "random +-25%", "real: stored->raw", "real: raw->raw"):
        o[f"{m}|{case}"] = {n: {k: r3(np.median(Z[f"{v}|{case}|{k}"])) for k in ("rmse", "peak", "adhesion")} for n, v in (("linear", "linear"), ("A1", "A1"), ("W2", "W2"))}
o["verdict_W2"] = {"15": "passes its plan", "38": "passes its plan", "8": "FAILS its plan: curve and adhesion error rise too much on normal data"}
o["note"] = "median error in % of each curve's range, offset in % of the median range, added to test curves only. W2 was never scored on the final rows 75-99. Six versions were compared on these folds, so W2 is slightly optimistic. That W2 does not change with the offset is built in; the measured part is its price on normal data. real = raw deflection channel of the same file, trained on stored or on raw curves"
dump("offset.json", o)

# 6. third dataset, polymer blends (Zenodo 15326266), scored once
D = pickle.load(open(S / "f/score3_final.pkl", "rb")); NAME = {"00014": "Fig4 PS-LDPE, 1493 cm-1", "00015": "Fig4 PS-LDPE, 1472 cm-1", "00096": "Fig2 PS-b-PMMA, 1730 cm-1", "00097": "Fig2 PS-b-PMMA, 1492 cm-1", "00030": "Fig1 dPS-b-PMMA", "00029": "Fig5 dPS-b-PMMA", "00032": "FigS5 PS-LDPE, +0.1 nm (NOT independent: same area as the development file)"}
LAB = ("13", "26", "5%", "10%", "25%"); AREAS = {"Fig4": ("00014", "00015"), "Fig2": ("00096", "00097"), "Fig1": ("00030",), "Fig5": ("00029",)}
V = {tuple(x.strip("' ") for x in l[1:l.index(")")].split(",")): l.split()[-1] for l in (S / "f/final3.txt").read_text().split("SUMMARY")[1].strip().splitlines()}; o = {"files": {}}
for q, name in NAME.items():
    out = D[q, None][0]; e = o["files"][q] = {"name": name, "samples": out[0]["N"]}
    for lab in LAB:
        R = [x for x in out if x["lab"] == lab]; e[lab] = {"points": R[0]["m"], "simple_version_vs_plan": V[q, "None", lab]}
        for n, v in (("linear", "linear"), ("cubic", "cubic"), ("fitted_mean_curve", "T2"), ("simple", "GW"), ("A1_exploratory", "A1"), ("W2_exploratory", "W2")):
            X = [x for x in R if x["method"] == v]
            if X: e[lab][n] = {"curve_%": r3(np.mean([x["rel"] for x in X])), "adhesion_nN": r3(np.mean([x["adhesion"] for x in X]))}
o["all_4_areas"] = {lab: "PASS" if all(V[q, "None", lab] == "PASS" for a in AREAS.values() for q in a) else "FAIL" for lab in LAB}
o["note"] = "curve_% = median error in % of each curve's range, adhesion = median error in nN. 50 full curves of the same map first. simple = one Gaussian, even points, the planned main method, mean of 5 draws. 5/10/25 % was the plan's main claim and FAILED. 13 and 26 points were a separate second test in the plan and passed. A1 and W2 had no pass criterion and used one draw: exploratory"
dump("third_dataset.json", o); print(o["all_4_areas"])
