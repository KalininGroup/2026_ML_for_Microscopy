"""Model selection on the new calibration (grouped CV, labels used only for scoring).

  py -3.14 -W ignore scripts/c5x_select.py

Questions answered, all by leave-one-sample-out (and leave-one-family-out where it differs):
  1. B at AC240 A0 4 nm alone, by radius band;
  2. two-stage: if the A0 4 nm estimate is below 12 nm, rescan at A0 2 nm and adopt that estimate;
  3. AC160 at its own operating point (A0 1 nm);
  4. A0 30 nm as the second condition for the large-tip ambiguity band;
  5. prefix study: how many settled lines are needed (long set, A0 4 nm).
Writes results/c5x/offline/selection.json and selection_predictions.csv.
"""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afmac.c5x import data, models, features  # noqa: E402

OUT = ROOT / "results" / "c5x" / "offline"
# same physical sample measured at A0 4 nm (cal1) and at A0 2 nm (op / cal2)
TWIN = {"O05_AC240_A2_r0": "S01_flat_r0", "O04_AC240_A2_r10": "S03_flat_r10", "Q01_A2_lam30_r14": "S07_lam30_r14",
        "Q02_A2_stiffsoft": "S09_stiffsoft", "Q03_A2_flat_r20": "S04_flat_r20", "Q04_A2_blazed_r08": "S10_blazed_r08",
        "Q05_A2_sin10_r10": "S08_sin10_r10"}
FAM = lambda s: "flat" if "flat" in s else s.split("_")[1] if "_" in s else s   # noqa: E731


def score(rows, key="est"):
    if not rows:
        return {}
    R = np.array([r["R"] for r in rows]); E = np.array([r[key] for r in rows])
    e = np.abs(E / R - 1) * 100
    cov = np.array([r["lo"] <= r["R"] <= r["hi"] for r in rows]) if key == "est" else np.zeros(len(rows), bool)
    out = dict(n=len(rows), MdAPE=float(np.median(e)), MAPE=float(np.mean(e)), worst=float(e.max()),
               within10=float(np.mean(e <= 10)), coverage=float(np.mean(cov)))
    for name, lo, hi in (("small", 0, 10), ("mid", 10, 50.1), ("large", 50.1, 1e9)):
        m = (R >= lo) & (R < hi)
        if m.any():
            out[f"MdAPE_{name}"] = float(np.median(e[m])); out[f"MAPE_{name}"] = float(np.mean(e[m]))
            out[f"worst_{name}"] = float(e[m].max()); out[f"cov_{name}"] = float(np.mean(cov[m]))
    return out


def main():
    recs = data.calib_files(("cal1", "op", "cal2", "cal160", "long"))
    k4 = ("AC240", 4.0, 0.5); k2 = ("AC240", 2.0, 0.5)
    a4 = [r for r in recs if models.key_of(r) == k4 and r["source"] == "cal1"]
    a2 = [r for r in recs if models.key_of(r) == k2]
    res, pred = {}, []
    # 1 + 2: A0 4 nm alone, and two-stage with A0 2 nm
    for gname, grp in (("LOSO", lambda s: s), ("LOFO", FAM)):
        rows1, rows2 = [], []
        for g in sorted({grp(r["sample"]) for r in a4}):
            tr4 = [r for r in a4 if grp(r["sample"]) != g]
            tr2 = [r for r in a2 if grp(TWIN.get(r["sample"], r["sample"])) != g]
            m = models.B().fit(tr4 + tr2)
            for r in [r for r in a4 if grp(r["sample"]) == g]:
                p = m.predict(r)
                row = dict(scheme=gname, sample=r["sample"], R=r["label"]["R_nm"], est=p["R"], lo=p["lo"], hi=p["hi"],
                           conf=p["conf"], stage="A4")
                rows1.append(row)
                twin2 = [x for x in a2 if TWIN.get(x["sample"]) == r["sample"]
                         and abs(x["label"]["R_nm"] - r["label"]["R_nm"]) < 1e-6]
                row2 = dict(row)
                if np.isfinite(p["R"]) and p["R"] < 12 and twin2:
                    p2 = m.predict(twin2[0])
                    if np.isfinite(p2["R"]) and not any("out of range" in f for f in p2["flags"]):
                        row2.update(est=p2["R"], lo=p2["lo"], hi=p2["hi"], conf=p2["conf"], stage="A2")
                rows2.append(row2)
        paired = [(a, b) for a, b in zip(rows1, rows2) if TWIN and b["sample"] in TWIN.values()]
        res[f"A4/{gname}"] = score(rows1)
        res[f"A4_only_on_paired_samples/{gname}"] = score([a for a, _ in paired])
        res[f"two_stage_on_paired_samples/{gname}"] = score([b for _, b in paired])
        pred += [dict(r, algo="B_A4") for r in rows1] + [dict(r, algo="B_two_stage") for r in rows2]
    # 2b: the A0 2 nm curve alone (its own LOSO), small radii
    rows = []
    for g in sorted({r["sample"] for r in a2}):
        m = models.B().fit([r for r in a2 if r["sample"] != g])
        for r in [r for r in a2 if r["sample"] == g]:
            p = m.predict(r)
            rows.append(dict(scheme="LOSO", sample=r["sample"], R=r["label"]["R_nm"], est=p["R"], lo=p["lo"], hi=p["hi"],
                             conf=p["conf"], stage="A2"))
    res["A2_alone/LOSO"] = score(rows); pred += [dict(r, algo="B_A2") for r in rows]
    # 3: AC160 at A0 1 nm
    a160 = [r for r in recs if r["probe"] == "AC160" and abs(r["A0_nm"] - 1.0) < 1e-6]
    rows = []
    for g in sorted({r["sample"] for r in a160}):
        m = models.B().fit([r for r in a160 if r["sample"] != g])
        for r in [r for r in a160 if r["sample"] == g]:
            p = m.predict(r)
            rows.append(dict(scheme="LOSO", sample=r["sample"], R=r["label"]["R_nm"], est=p["R"], lo=p["lo"], hi=p["hi"],
                             conf=p["conf"], stage="AC160_A1"))
    res["AC160_A1/LOSO"] = score(rows); res["AC160_A1/samples"] = sorted({r["sample"] for r in a160})
    pred += [dict(r, algo="B_AC160") for r in rows]
    # 4: A0 30 nm: does it separate 17-30 nm tips from large no-meniscus tips?
    a30 = [r for r in recs if models.key_of(r) == ("AC240", 30.0, 0.5)]
    res["A30_force_by_R"] = {r["sample"]: {f'{r["label"]["R_nm"]:g}': round(r["agg"]["mf_med"], 2) for r in a30
                                            if r["sample"] == s} for s in sorted({x["sample"] for x in a30})
                             for r in a30[:1]}
    res["A30_force_by_R"] = {s: {f'{r["label"]["R_nm"]:g}': [round(r["agg"]["mf_med"], 2), round(r["agg"]["mf_p05"], 2)]
                                 for r in a30 if r["sample"] == s} for s in sorted({x["sample"] for x in a30})}
    # 5: prefix study on the long set (the curve from cal1, A0 4 nm)
    m = models.B().fit(a4)
    pref = {}
    for r in [r for r in recs if r["source"] == "long"]:
        L = r["lines"]
        for n in (3, 5, 7, 9, 13, 17, 25, len(L)):
            if n > len(L):
                continue
            ests = []
            for start in range(0, len(L) - n + 1, max(1, (len(L) - n) // 6 or 1)):
                rr = dict(r, agg=features.aggregate(L[start:start + n]))
                ests.append(m.predict(rr)["R"])
            e = np.abs(np.array(ests) / r["label"]["R_nm"] - 1) * 100
            pref.setdefault(f'{r["label"]["R_nm"]:g}', {})[n] = dict(MdAPE=float(np.median(e)), worst=float(e.max()),
                                                                      windows=len(ests))
    res["prefix_long"] = pref
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(res, indent=1))
    with open(OUT / "selection_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["algo", "scheme", "sample", "R", "est", "lo", "hi", "conf", "stage"])
        w.writeheader(); w.writerows(pred)
    for k, v in res.items():
        if isinstance(v, dict) and "MdAPE" in v:
            print(f"{k:42s} n {v['n']:3d} MdAPE {v['MdAPE']:6.2f} small {v.get('MdAPE_small', np.nan):6.1f} "
                  f"(mean {v.get('MAPE_small', np.nan):5.1f}, worst {v.get('worst_small', np.nan):6.1f}) "
                  f"mid worst {v.get('worst_mid', np.nan):5.1f} large worst {v.get('worst_large', np.nan):5.1f} "
                  f"cov {v['coverage']:.2f}")
    print("A30:", json.dumps(res["A30_force_by_R"]))
    print("prefix:", json.dumps(res["prefix_long"]))


if __name__ == "__main__":
    main()
