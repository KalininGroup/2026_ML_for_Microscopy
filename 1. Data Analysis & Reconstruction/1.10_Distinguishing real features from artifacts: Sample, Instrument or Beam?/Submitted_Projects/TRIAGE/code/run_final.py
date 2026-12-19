"""Final model = LR-Main v2 (sample / instrument / beam, unchanged) + instrument kind + onset frame (bonus).

    python code/run_final.py               # uses cached bonus features in features/bonus_*.csv if present
    python code/run_final.py --recompute   # recompute bonus features from the .npz series (~2-4 min, 4 cores)

Steps
 1. Main label: the saved v2 model (model/lr_model.joblib) on the cached v2 features -> sample / instrument / beam.
    Nothing about it changes here: dev stays 28/30, 92.4.
 2. Bonus features (code/bonus/bonus_features.py) for sim NF1 + NF2 (training), sim NF3 (held-out check) and the
    organizer's 90 cases.
 3. Kind model (code/bonus/kind_model.py): 3 x 5-fold CV on the 100 simulated instrument cases of NF1 + NF2, then
    trained on all 100, then checked once on NF3's instrument cases (same case plans, new noise / stage draws).
 4. For every organizer case the main LR calls 'instrument': kind, its probability, onset frame. Others: none.
Kind and onset can only be validated on simulation: the organizer dev labels have origin only.
"""
import argparse, csv, json, sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "bonus"))
import features as F  # noqa: E402  (v2 main-model features)
from model import macro, official  # noqa: E402,F401
import bonus_features as BF  # noqa: E402
from kind_model import KindModel, onset_frame, TRUE_KIND  # noqa: E402

D = ROOT / "data"
BSETS = {"sim_NF1": D / "sim_NF1", "sim_NF2": D / "sim_NF2", "sim_NF3_syn03": D / "sim_NF3_timing_fix" / "syn03",
         "sim_NF3_syn04": D / "sim_NF3_timing_fix" / "syn04", "organizer": D / "organizer"}


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def write(p, rows, cols=None):
    cols = cols or list(rows[0].keys())
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def bonus(recompute):
    out = {}
    for name, d in BSETS.items():
        p = ROOT / "features" / f"bonus_{name}.csv"
        if recompute or not p.exists():
            print("computing bonus features for", name, flush=True)
            write(p, BF.compute(d))
        out[name] = read(p)
    return out


def labelled_instr(rows, origins):
    return [r for r in rows if origins.get(r["case"]) == "instrument" and r["artifact"] in TRUE_KIND]


def score(rows, kinds):
    tk = [TRUE_KIND[r["artifact"]] for r in rows]
    on = [onset_frame(r, k) for r, k in zip(rows, kinds)]
    tru = [int(float(r["onset_true"])) for r in rows]
    per = {}
    for a in sorted(set(r["artifact"] for r in rows)):
        i = [j for j, r in enumerate(rows) if r["artifact"] == a]
        per[a] = (np.mean([kinds[j] == tk[j] for j in i]), np.mean([on[j] == tru[j] for j in i]), len(i))
    return dict(kind=np.mean([k == t for k, t in zip(kinds, tk)]), onset=np.mean([o == t for o, t in zip(on, tru)]),
                onset1=np.mean([abs(o - t) <= 1 for o, t in zip(on, tru)]), n=len(rows), per=per)


def fmt(s):
    per = ", ".join(f"{a} {k:.0%}/{o:.0%} (n={n})" for a, (k, o, n) in s["per"].items())
    return (f"kind {s['kind']:.1%} | onset exact {s['onset']:.1%} | onset within 1 frame {s['onset1']:.1%} | "
            f"n={s['n']}\n    per artifact (kind/onset): {per}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--recompute", action="store_true"); a = ap.parse_args()
    lines = []
    def say(s=""):
        print(s); lines.append(s)

    # ---- 1. main v2 labels (unchanged)
    m = joblib.load(ROOT / "model" / "lr_model.joblib")
    dev = F.read_csv(ROOT / "features" / "organizer_dev.csv")
    test = F.read_csv(ROOT / "features" / "organizer_test.csv")
    pd_, Pd = m.predict(dev)
    pt, Pt = m.predict(test)
    y = [r["origin"] for r in dev]
    say(f"Main LR v2 on organizer dev: {sum(p == t for p, t in zip(pd_, y))}/{len(y)} right | macro-F1 "
        f"{macro(y, pd_):.3f} | official-style {official(dev, pd_):.1f}  (crystal never-beam rule off; with it: 28/30, 92.4)")

    # ---- 2. bonus features
    B = bonus(a.recompute)
    lab = {}
    for name, d in BSETS.items():
        if name == "organizer":
            continue
        lf = d / ("labels.csv" if (d / "labels.csv").exists() else "dev_labels.csv")
        lab[name] = {r["case"]: r["origin"] for r in read(lf)}
    train = labelled_instr(B["sim_NF1"], lab["sim_NF1"]) + labelled_instr(B["sim_NF2"], lab["sim_NF2"])
    nf3 = labelled_instr(B["sim_NF3_syn03"], lab["sim_NF3_syn03"]) + labelled_instr(B["sim_NF3_syn04"], lab["sim_NF3_syn04"])

    # ---- 3. kind model: CV on NF1+NF2, train on all, held-out NF3
    from sklearn.model_selection import StratifiedKFold
    yk = np.array([TRUE_KIND[r["artifact"]] for r in train])
    cvk = [None] * 3
    allrows, allk = [], []
    for rep in range(3):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(train, yk):
            km = KindModel().fit([train[i] for i in tr])
            k, _ = km.predict([train[i] for i in te])
            allrows += [train[i] for i in te]; allk += k
    say(f"\nKind + onset, 3 x 5-fold CV on the {len(train)} simulated instrument cases of NF1 + NF2:")
    say("  " + fmt(score(allrows, allk)))
    km = KindModel().fit(train)
    k3, _ = km.predict(nf3)
    say(f"\nKind + onset, trained on NF1 + NF2, held-out check on NF3 ({len(nf3)} instrument cases, never used to fit):")
    say("  " + fmt(score(nf3, k3)))
    joblib.dump(km, ROOT / "model" / "kind_model.joblib")
    json.dump(km.to_json(), open(ROOT / "model" / "kind_model.json", "w"), indent=1)

    # ---- 4. organizer cases
    org = {r["case"]: r for r in B["organizer"]}
    def bonus_cols(rows, pred):
        out = []
        for r, p in zip(rows, pred):
            if p != "instrument":
                out.append(dict(instrument_kind="none", p_kind="", onset_frame="none")); continue
            b = org[r["case"]]
            k, P = km.predict([b])
            o = onset_frame(b, k[0])
            out.append(dict(instrument_kind=k[0], p_kind=f"{P[0].max():.2f}", onset_frame=str(o) if o > 0 else "none"))
        return out
    bd, bt = bonus_cols(dev, pd_), bonus_cols(test, pt)
    devrows = [dict(case=r["case"], specimen=r["specimen"], true_origin=r["origin"], origin=p, ok=p == r["origin"],
                    p_sample=f"{q[0]:.3f}", p_instrument=f"{q[1]:.3f}", p_beam=f"{q[2]:.3f}", **b)
               for r, p, q, b in zip(dev, pd_, Pd, bd)]
    testrows = [dict(case=r["case"], specimen=r["specimen"], origin=p, p_sample=f"{q[0]:.3f}", p_instrument=f"{q[1]:.3f}",
                     p_beam=f"{q[2]:.3f}", **b) for r, p, q, b in zip(test, pt, Pt, bt)]
    write(ROOT / "results" / "final_dev_predictions.csv", devrows)
    write(ROOT / "results" / "final_test_predictions.csv", testrows)
    write(ROOT / "results" / "final_test_submission.csv", testrows, ["case", "origin", "instrument_kind", "onset_frame"])
    for name, rows in (("dev", devrows), ("test", testrows)):
        ins = [r for r in rows if r["origin"] == "instrument"]
        kc = {k: sum(r["instrument_kind"] == k for r in ins) for k in ("detector", "drift", "optics")}
        oc = {o: sum(r["onset_frame"] == o for r in ins) for o in ("1", "2", "3", "4", "none")}
        say(f"\nOrganizer {name}: {len(ins)} called instrument | kinds {kc} | onset frames {oc}")
    say("\nKind and onset have no organizer labels (dev labels are origin only): they are validated on simulation only.")
    (ROOT / "results" / "final_scores.txt").write_text("\n".join(lines) + "\n")
