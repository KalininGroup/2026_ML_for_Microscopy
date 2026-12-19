"""Shared loading, rule features and model definitions (imported by study, final, ablation, make_figures)."""
import json, csv
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from features import NAMES
from scoring import score, LAB
import engine_v2 as E
from paths import DATA, TWIN, FEAT, jsonl

REASONS = ["consistent", "detector", "motion", "lag", "step", "collapse", "spectrum", "prior", "evolution"]
RNAMES = [f"rule_{x}" for x in LAB] + [f"why_{x}" for x in REASONS]
ALL_NAMES = NAMES + RNAMES
META_NAMES = ["kV", "log_dose", "log_counts"] + [n for n in NAMES if n.startswith("is_")]


def load():
    meta = {}
    for fn in ("meta_nonbio.jsonl", "meta_bio.jsonl"):
        for l in jsonl(TWIN / fn):
            m = json.loads(l)
            assert m["case"] not in meta, f"duplicate twin id {m['case']}"
            meta[m["case"]] = m
    syn = [json.loads(l) for fn in ("twin_nonbio.jsonl", "twin_bio.jsonl") for l in jsonl(FEAT / fn)]
    syn = sorted([r for r in syn if r["case"] in meta], key=lambda r: (r["case"], r["n"]))
    keys = [(r["case"], r["n"]) for r in syn]
    assert len(keys) == len(set(keys)), "duplicate twin feature rows"
    cases = {c["case"]: c for c in csv.DictReader(open(DATA / "cases.csv"))}
    lab = {r["case"]: r["origin"] for r in csv.DictReader(open(DATA / "dev_labels.csv"))}
    real = sorted([json.loads(l) for l in jsonl(FEAT / "challenge.jsonl")], key=lambda r: (r["case"], r["n"]))
    return meta, syn, cases, lab, real


META, SYN, CASES, LAB_DEV, REAL = load()


def info(case):
    return META[case] if case in META else CASES[case]


def calibrate(rows):
    """v2 apoferritin reference + dose boundary from twin controls only (never challenge labels).
    Always pass only the rows of the current training fold."""
    pool = [("bio", float(META[r["case"]]["dose_e_per_A2_per_s"]), META[r["case"]]["origin"], r["e"])
            for r in rows if META[r["case"]]["specimen"] == "bio"]
    return E.calibration(pool)


def rule(r, cal):
    m = info(r["case"])
    d = E.infer(r["e"], m["specimen"], float(m["dose_e_per_A2_per_s"]), cal)  # errors propagate: no silent "sample"
    return d["origin"], d["reason"]


def arrays(rows, cal=None):
    """cal=None: the 27 evidence features only. With cal: plus the 12 v2 rule outputs."""
    out = []
    for r in rows:
        v = list(r["x"])
        if cal is not None:
            o, why = rule(r, cal)
            v += [float(o == x) for x in LAB] + [float(why == x) for x in REASONS]
        out.append(v)
    return np.array(out)


def model(kind="logistic"):
    if kind == "tree":
        return DecisionTreeClassifier(max_depth=4, min_samples_leaf=15, class_weight="balanced", random_state=0)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000, class_weight="balanced"))


def folds(rows, y, k=5):
    """Fixed outer folds, grouped by case id so all prefixes of a series share a fold."""
    ids = sorted({r["case"] for r in rows})
    yy = {r["case"]: v for r, v in zip(rows, y)}
    skf = StratifiedKFold(k, shuffle=True, random_state=0)
    fold_of = {}
    for f, (_, te) in enumerate(skf.split(ids, [yy[i] for i in ids])):
        for i in te:
            fold_of[ids[i]] = f
    return np.array([fold_of[r["case"]] for r in rows])


def cv_predict(rows, y, hybrid=True, kind="logistic", keep=None, proba=False, k=5):
    """Cross-validated predictions with the rule reference recalibrated inside each training fold."""
    fo = folds(rows, y, k)
    pred = np.empty(len(rows), dtype=object); P = np.zeros((len(rows), 3))
    for f in range(k):
        tr, te = fo != f, fo == f
        trr = [r for r, b in zip(rows, tr) if b]
        trc = {r["case"] for r in trr}
        cal = calibrate([r for r in SYN if r["n"] == 5 and r["case"] in trc]) if hybrid else None
        Xtr, Xte = arrays(trr, cal), arrays([r for r, b in zip(rows, te) if b], cal)
        if keep is not None:
            Xtr, Xte = Xtr[:, keep], Xte[:, keep]
        m = model(kind).fit(Xtr, y[tr]); pred[te] = m.predict(Xte)
        if proba:
            P[te] = m.predict_proba(Xte)[:, [list(m.classes_).index(c) for c in LAB]]
    return (pred.astype(str), P) if proba else pred.astype(str)
