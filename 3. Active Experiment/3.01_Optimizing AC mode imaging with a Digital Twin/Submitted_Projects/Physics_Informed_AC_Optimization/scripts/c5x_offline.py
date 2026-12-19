"""Challenge 5 offline analysis: dataset inventory, Algorithm A reproduction, grouped
cross-validation of estimators A-E, sample-independence, line-count prefixes, operating-point
sensitivity, synthetic geometry tests.  No twin access.

  py -3.14 scripts/c5x_offline.py            -> results/c5x/offline/*.csv|json

Validation units are conditions (one radius on one sample at one operating point); the lines
of a condition are never split across train and test. Curves and residual models are rebuilt
inside every training fold. True radii are read only for fitting and scoring.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afmac.c5x import calib, data, features, geometry, models  # noqa: E402

OUT = ROOT / "results" / "c5x" / "offline"
OP = ("AC240", 4.0, 0.5)


def save_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def metrics(rows, key="est"):
    """rows with R (true) and est, lo, hi."""
    R = np.array([r["R"] for r in rows], float)
    E = np.array([r[key] for r in rows], float)
    ok = np.isfinite(E)
    if not ok.any():
        return {}
    R, E = R[ok], E[ok]
    pe = 100 * (E / R - 1)
    ape = np.abs(pe)
    lo = np.array([r.get("lo", np.nan) for r in rows], float)[ok]
    hi = np.array([r.get("hi", np.nan) for r in rows], float)[ok]
    cov = (lo <= R) & (R <= hi)
    out = dict(n=int(ok.size), failed=int((~ok).sum()), MdAPE=float(np.median(ape)), MAPE=float(np.mean(ape)),
               worst=float(ape.max()), p90_abs_nm=float(np.percentile(np.abs(E - R), 90)),
               RMSE_nm=float(np.sqrt(np.mean((E - R) ** 2))), MdAE_nm=float(np.median(np.abs(E - R))),
               log_rmse=float(np.sqrt(np.mean(np.log(E / R) ** 2))), bias_pct=float(np.median(pe)),
               within1=float(np.mean(ape <= 1)), within5=float(np.mean(ape <= 5)), within10=float(np.mean(ape <= 10)),
               within20=float(np.mean(ape <= 20)), coverage=float(np.mean(cov)) if np.isfinite(lo).any() else None,
               width_med=float(np.median(hi / lo)) if np.isfinite(lo).any() else None)
    for lab, a, b in (("small", 0, 10), ("mid", 10, 50.01), ("large", 50.01, 1e9)):
        s = (R >= a) & (R < b)
        if s.any():
            out[f"MdAPE_{lab}"] = float(np.median(ape[s]))
            out[f"worst_{lab}"] = float(ape[s].max())
            out[f"cov_{lab}"] = float(np.mean(cov[s]))
    return out


def make(name):
    return {"A": lambda: models.A(),
            "B": lambda: models.B(),
            "C": lambda: models.Residual("gp"),
            "D": lambda: models.Residual("et"),
            "D_rf": lambda: models.Residual("rf"),
            "D_gbr": lambda: models.Residual("gbr"),
            "E": lambda: models.E("gp")}[name]()


def predict_rows(model, recs, fold, extra=None):
    out = []
    for r in recs:
        p = model.predict(r)
        out.append(dict(fold=fold, sample=r["sample"], family=r["family"], source=r["source"], R=r["label"]["R_nm"],
                        rough_set=r["rough_set_nm"], rough_meas=r["agg"].get("rough_d1"), est=p["R"], lo=p["lo"],
                        hi=p["hi"], conf=p.get("conf"), flags="; ".join(p.get("flags", [])),
                        corr=p.get("parts", {}).get("corr"), corr_used=p.get("parts", {}).get("corr_used"),
                        **(extra or {})))
    return out


def cv(recs, algo, scheme, test_filter=None):
    """scheme: 'sample' (leave one sample out), 'family' (leave one family out),
    'radius' (leave each radius out of every curve), 'sample+radius'."""
    rows = []
    if scheme in ("sample", "family"):
        for g in sorted({r[scheme] for r in recs}):
            tr = [r for r in recs if r[scheme] != g]
            te = [r for r in recs if r[scheme] == g and (test_filter is None or test_filter(r))]
            if not te or len({r["sample"] for r in tr}) < 2:
                continue
            rows += predict_rows(make(algo).fit(tr), te, g)
    elif scheme in ("radius", "sample+radius"):
        Rs = sorted({round(r["label"]["R_nm"], 4) for r in recs})
        for R in Rs[1:-1]:                                  # interior radii only (interpolation)
            for g in (sorted({r["sample"] for r in recs}) if scheme == "sample+radius" else [None]):
                tr = [r for r in recs if round(r["label"]["R_nm"], 4) != R and (g is None or r["sample"] != g)]
                te = [r for r in recs if round(r["label"]["R_nm"], 4) == R and (g is None or r["sample"] == g)
                      and (test_filter is None or test_filter(r))]
                if te:
                    rows += predict_rows(make(algo).fit(tr), te, f"R{R}" + (f"/{g}" if g else ""))
    return rows


def sample_independence(rows):
    by = {}
    for r in rows:
        by.setdefault(round(r["R"], 3), []).append(r["est"])
    out = []
    for R, e in sorted(by.items()):
        e = np.array(e, float)
        e = e[np.isfinite(e)]
        if e.size >= 2:
            out.append(dict(R=R, n_samples=int(e.size), mean=float(e.mean()), sd=float(e.std(ddof=1)),
                            cv_pct=float(100 * e.std(ddof=1) / e.mean()), max_dev_pct=float(100 * np.max(np.abs(e / R - 1)))))
    return out


def prefixes(recs, model):
    """Estimate from the first n settled lines of each condition (n = 1, 2, 4, ...)."""
    out = []
    for r in recs:
        L = r["lines"]
        for n in (1, 2, 3, 4, 7, 8, 12, 16, 24, 31):
            if n > len(L):
                continue
            rr = dict(r, agg=features.aggregate(L[:n]))
            p = model.predict(rr)
            out.append(dict(sample=r["sample"], R=r["label"]["R_nm"], n_lines=n, est=p["R"],
                            ape=abs(100 * (p["R"] / r["label"]["R_nm"] - 1))))
    return out


def sensitivity(recs_by_op):
    """dF/dlnR (nN per e-fold) and the inverse error sigma_lnR = sigma_F / slope, per op."""
    out = []
    for key, recs in recs_by_op.items():
        if len({r["label"]["R_nm"] for r in recs}) < 4:
            continue
        c = calib.build(recs, "median", "median", "iso_pchip")
        for R in c.R:
            s = c.slope(R)
            sF = max(0.5 * c.spread_at(R), 0.01)
            out.append(dict(probe=key[0], A0=key[1], r=key[2], R=float(R), F=float(-c.forward(R)), slope=s,
                            sample_spread=float(c.spread_at(R)), sigma_lnR_from_samples=sF / max(s, 1e-4),
                            n_samples=c.n_samples))
    return out


def synthetic_geometry():
    pix, m, out = 1.5625, 12, []
    for kind in ("spikes", "particles", "steps", "rough", "sine", "flat"):
        for R in (3, 8, 20, 50):
            for noise in (0.0, 0.05, 0.1):
                rng = np.random.default_rng(1)
                P = geometry.tip_profile(R, 20, pix, m)
                lines = []
                for i in range(12):
                    S = geometry.synthetic(kind, rng=rng) if kind == "rough" else np.roll(geometry.synthetic(kind), 3 * i)
                    lines.append(geometry.dilate1(S, P) + rng.normal(0, noise, S.size))
                g = geometry.bound_from_image(np.array(lines), pix, noise=noise, m=m)
                out.append(dict(surface=kind, R=R, noise=noise, R_fit=g["R"], informative=g["informative"],
                                bound_holds=bool(g["R"] >= 0.9 * R) if np.isfinite(g["R"]) else None))
    return out


def main():
    t0 = time.time()
    leg = data.legacy_tables()
    sweeps = data.legacy_sweeps()
    bench = data.bench_c5()
    new = data.calib_files()
    allrec = leg + sweeps + new
    save_csv("dataset_conditions", data.table_rows(allrec + bench))
    inv = dict(conditions=len(allrec), raw_conditions=sum(r["raw_available"] for r in allrec),
               samples=len({(r["source"], r["sample"]) for r in allrec}),
               families=sorted({r["family"] for r in allrec}), radii=sorted({round(r["label"]["R_nm"], 2) for r in allrec}),
               probes=sorted({r["probe"] for r in allrec}),
               operating_points=sorted({f"{r['probe']} A0 {r['A0_nm']:g} r {r['r']:g}" for r in allrec}),
               bench_runs=len(bench))
    print(json.dumps(inv, indent=1))
    res = {"inventory": inv}

    # ---------------- A reproduction
    rows = []
    for probe in ("AC240", "AC160"):
        rr = [r for r in leg if r["probe"] == probe]
        for s in sorted({r["sample"] for r in rr}):
            m = models.A().fit([r for r in rr if r["sample"] != s])
            rows += predict_rows(m, [r for r in rr if r["sample"] == s], s, {"probe": probe})
    save_csv("A_legacy_loso", rows)
    res["A_legacy_loso"] = {p: metrics([r for r in rows if r["probe"] == p]) for p in ("AC240", "AC160")}
    mA = models.A().fit([r for r in leg if r["probe"] == "AC240"])
    brow = []
    for r in bench:
        p = mA.predict(r)
        brow.append(dict(sample=r["sample"], R=r["label"]["R_nm"], est=p["R"], lo=p["lo"], hi=p["hi"],
                         saved_est=r["A_estimate_nm"], rough_set=r["rough_set_nm"]))
    save_csv("A_bench", brow)
    res["A_bench"] = metrics(brow)

    # ---------------- AC240 deployed operating point: grouped CV of A-E
    op = [r for r in new if (r["probe"], r["A0_nm"], r["r"]) == OP and r["source"] == "cal1"]
    res["cv"] = {}
    allrows = []
    for algo in ("A", "B", "C", "D", "D_rf", "D_gbr", "E"):
        for scheme in ("sample", "family", "radius", "sample+radius"):
            if scheme in ("radius", "sample+radius") and algo not in ("A", "B", "E"):
                continue
            if algo in ("C", "D", "D_rf", "D_gbr", "E") and not any(r["raw_available"] for r in op):
                continue
            t1 = time.time()
            rows = cv(op, algo, scheme)
            for r in rows:
                r.update(algo=algo, scheme=scheme)
            allrows += rows
            raw_rows = [r for r in rows if r["source"] != "table"]
            res["cv"][f"{algo}/{scheme}"] = dict(all=metrics(rows), new_raw=metrics(raw_rows),
                                                 seconds=time.time() - t1)
            print(f"{algo:6s} {scheme:14s} all MdAPE {res['cv'][f'{algo}/{scheme}']['all'].get('MdAPE', np.nan):6.2f}"
                  f"  raw-only MdAPE {res['cv'][f'{algo}/{scheme}']['new_raw'].get('MdAPE', np.nan):6.2f}"
                  f"  worst {res['cv'][f'{algo}/{scheme}']['all'].get('worst', np.nan):6.1f}"
                  f"  cov {res['cv'][f'{algo}/{scheme}']['all'].get('coverage', np.nan)}", flush=True)
    save_csv("cv_predictions", allrows)
    # transfer: models trained on all new calibration conditions, tested on the deployed-table samples
    # (per-line medians only: no p05, no roughness) and on the 8 original benchmark runs (A's value only)
    tr_rows = []
    for algo in ("A", "B"):
        m = make(algo).fit(op)
        for r in [x for x in leg if x["probe"] == "AC240"] + bench:
            p = m.predict(r)
            tr_rows.append(dict(algo=algo, set=r["source"], sample=r["sample"], R=r["label"]["R_nm"], est=p["R"],
                                lo=p["lo"], hi=p["hi"], flags="; ".join(p.get("flags", []))))
    save_csv("transfer_legacy_bench", tr_rows)
    res["transfer"] = {f"{a}/{s_}": metrics([r for r in tr_rows if r["algo"] == a and r["set"] == s_])
                       for a in ("A", "B") for s_ in ("table", "bench")}
    res["sample_independence"] = {a: sample_independence([r for r in allrows if r["algo"] == a and r["scheme"] == "sample"])
                                  for a in ("A", "B", "C", "D", "E")}
    # ---------------- prefixes, sensitivity, synthetic geometry
    if new:
        pre = prefixes([r for r in op if r["raw_available"] and len(r["lines"]) >= 4], models.B().fit(op))
        save_csv("prefixes", pre)
        long = [r for r in new if r["source"] == "long"]
        if long:
            save_csv("prefixes_long", prefixes(long, models.B().fit(op)))
    by_op = {}
    for r in leg + sweeps + new:
        by_op.setdefault((r["probe"], r["A0_nm"], r["r"]), []).append(r)
    save_csv("sensitivity", sensitivity(by_op))
    save_csv("synthetic_geometry", synthetic_geometry())
    res["seconds"] = time.time() - t0
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"done in {res['seconds']:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
