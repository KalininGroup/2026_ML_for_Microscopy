import csv, numpy as np, sys
sys.path.insert(0, ".")
from baseline import features, classify
cases = {r["case"]: r for r in csv.DictReader(open("data/cases.csv"))}
lab = {r["case"]: r["origin"] for r in csv.DictReader(open("data/dev_labels.csv"))}
for k in sorted(lab, key=lambda k: (lab[k], cases[k]["specimen"])):
    c = cases[k]; d = np.load("data/" + c["file"])
    f = d["frames"].astype(float); s = d["stage_nm"]
    x = features(d["frames"], s, float(c["pixel_A"]))
    print(f"{k} {lab[k]:10s} {classify(x):10s} {c['specimen']:4s} kV{c['kV']} px{float(c['pixel_A']):.3f} dose{float(c['dose_e_per_A2_per_s']):8.2f} cnt{c['counts_per_px']:>6s} mean{np.round(f.mean((1,2))/f.mean(),3)} drift{x['drift']:.1f} hot{x['hot']} col{x['column']:.2f} match{np.round(x['match'],2)} stage{np.round(s,2).tolist()}")
