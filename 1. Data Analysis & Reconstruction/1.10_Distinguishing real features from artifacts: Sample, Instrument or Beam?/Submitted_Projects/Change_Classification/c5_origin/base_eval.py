"""Baseline features + rule classifier on dev; cache features for all 90 cases."""
import csv, pickle, sys, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "tem-view-hackathon-2026", "challenges", "05-sample-instrument-beam")
sys.path.insert(0, D)
import baseline as B

cases = list(csv.DictReader(open(os.path.join(D, "data", "cases.csv"))))
lab = {r["case"]: r["origin"] for r in csv.DictReader(open(os.path.join(D, "data", "dev_labels.csv")))}
feats = {}
for c in cases:
    d = np.load(os.path.join(D, "data", c["file"]))
    feats[c["case"]] = B.features(d["frames"], d["stage_nm"], float(c["pixel_A"]))
pickle.dump(feats, open(os.path.join(ROOT, "c5_origin", "base_feats.pkl"), "wb"))
pred = {c["case"]: B.classify(feats[c["case"]]) for c in cases}
sys.path.insert(0, D)
import score_origin as S
rows = [dict(case=c["case"], split="test", origin=lab[c["case"]], specimen=c["specimen"]) for c in cases if c["case"] in lab]
pairs = [(r["origin"], pred[r["case"]]) for r in rows]
hard = [(r["origin"], pred[r["case"]]) for r in rows if r["specimen"] in S.CONTESTED]
print("baseline on dev: macroF1 all %.1f contested %.1f (n=%d, contested n=%d)" % (S.macro_f1(pairs), S.macro_f1(hard), len(pairs), len(hard)))
import collections
print(collections.Counter(pairs))
for r in rows:
    f = feats[r["case"]]
    print(r["case"], r["specimen"], r["origin"], "->", pred[r["case"]], "drift %.1f hot %d col %.2f" % (f["drift"], f["hot"], f["column"]), "match", np.round(f["match"], 2))
