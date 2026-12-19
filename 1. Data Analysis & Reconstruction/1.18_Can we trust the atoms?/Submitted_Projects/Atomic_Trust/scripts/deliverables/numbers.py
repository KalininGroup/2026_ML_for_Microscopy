"""Every number shown in the deliverables, read from the pipeline's result files.

Nothing here is typed by hand except the experimental-set numbers already measured and reported in
SOLUTION.md (section 6), used only while results/experimental/ does not exist yet. Anything missing is
returned as None and shown as "pending" by the deck, the write-up, the pitch and the form answers.
"""
from __future__ import annotations

import math
from pathlib import Path

PENDING = "pending"

ENHANCER_NAMES = {"raw": "raw (no enhancement)", "gauss": "Gaussian", "median": "median", "tv": "total variation",
                  "wavelet": "wavelet", "nlm": "non-local means", "bm3d": "BM3D", "unet_n2v": "Noise2Void U-Net",
                  "unet_sbd": "supervised U-Net"}
DETECTOR_NAMES = {"v1": "starter detector (v1)", "v2": "spacing-adaptive detector (v2)",
                  "heat": "heatmap U-Net ensemble", "plseg": "ParticleLocSeg network"}

# Measured on the official experimental set before the full run (SOLUTION.md, section 6).
MEASURED_REPRODUCTION = {"raw": (0.9436, 0.4103), "gaussian": (0.9274, 0.2609)}
MEASURED_EXPERIMENTAL = [("raw", 0.9436, 0.9629), ("gauss", 0.9387, 0.9642), ("bm3d", 0.9427, 0.9615),
                         ("nlm", 0.9421, 0.9621)]


def fmt(x, nd=3, pct=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return PENDING
    return f"{x:.{max(nd - 2, 0)}%}" if pct else f"{x:.{nd}f}"


def _row(df, **kw):
    if df is None:
        return None
    s = df
    for k, v in kw.items():
        if k not in s:
            return None
        s = s[s[k] == v]
    return s.iloc[0] if len(s) else None


def _get(row, col):
    if row is None or col not in row.index:
        return None
    v = row[col]
    try:
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
    except (TypeError, ValueError):
        return None


def collect(results: Path) -> dict:
    from trust118 import report

    r = report.load(results)
    N: dict = {"results_dir": str(results)}
    fz = r.get("freeze") or {}
    ch = fz.get("choice") or {}
    m, d = ch.get("method"), ch.get("detector")
    N["frozen"] = bool(fz)
    N["fingerprint"] = fz.get("fingerprint")
    N["main_method"], N["main_detector"] = m, d
    N["main_track"] = f"{ENHANCER_NAMES.get(m, m)} + {DETECTOR_NAMES.get(d, d)}" if m else None
    N["main_short"] = f"{m} + {d}" if m else None

    # ---- reproduction of the starter
    rep = r.get("reproduction")
    if rep and "experimental" in rep:
        e = rep["experimental"]
        N["repro"] = {k: (e[k]["f1"], e[k]["mean_error_px"], e[k]["match"]) for k in ("raw", "gaussian")}
        N["repro_ladder_ok"] = all(v["match"] for s in rep.values() for v in s.values())
    else:
        N["repro"] = {k: (f, e, True) for k, (f, e) in MEASURED_REPRODUCTION.items()}
        N["repro_ladder_ok"] = None

    # ---- ladder: does enhancement help?
    L = r["ladder"]
    full = L["full"]
    N["have_ladder"] = full is not None
    ladder_rows = []
    if full is not None:
        ap = L["ap"]
        for meth in ENHANCER_NAMES:
            r1, r2 = _row(full, method=meth, detector="v1"), _row(full, method=meth, detector="v2")
            if r1 is None and r2 is None:
                continue
            a = _row(ap, method=meth)
            ladder_rows.append(dict(method=meth, name=ENHANCER_NAMES[meth], f1_v1=_get(r1, "f1"), f1_v2=_get(r2, "f1"),
                                    err_v1=_get(r1, "mean_error_px"), err_v2=_get(r2, "mean_error_px"),
                                    fail_v1=_get(r1, "failure_rate"), ap_v2=_get(a, "ap")))
    N["ladder_table"] = ladder_rows
    main, raw = (_row(full, method=m, detector=d), _row(full, method="raw", detector=d)) if m else (None, None)
    N["ladder_n"] = int(_get(main, "n_images")) if main is not None else None
    for k, row in (("main", main), ("raw", raw)):
        N[f"ladder_{k}_f1"] = _get(row, "f1")
        N[f"ladder_{k}_f1_ci"] = (_get(row, "f1_lo"), _get(row, "f1_hi"))
        N[f"ladder_{k}_err"] = _get(row, "mean_error_px")
        N[f"ladder_{k}_fail"] = _get(row, "failure_rate")
    for k in ("heat", "plseg"):
        N[f"ladder_learned_{k}_f1"] = _get(_row(full, method="raw", detector=k), "f1")

    # error attribution of the main enhancer (sum over evaluation images)
    att = None
    if d in ("v1", "v2") and (results / "ladder" / f"attribution_{d}.csv").exists():
        import pandas as pd
        a = pd.read_csv(results / "ladder" / f"attribution_{d}.csv")
        a = a[a.method == m] if m in set(a.method) else a[a.method == "gauss"]
        cols = ["detector_limit", "lost_to_noise", "rescued", "destroyed", "found_both", "shifted", "improved",
                "invented", "fp_removed"]
        att = {c: int(a[c].sum()) for c in cols if c in a} | {"n_ref": int(a.n_ref.sum()),
                                                             "method": str(a.method.iloc[0]) if len(a) else None}
    N["attribution"] = att

    # ---- trust
    sel = L["selective"]
    for sig, key in (("conf_model", "conf"), ("conf", "guarded"), ("score_median", "starter")):
        s = _row(sel, method="raw", detector=d, signal=sig) if d else None
        N[f"auroc_{key}"], N[f"augrc_{key}"] = _get(s, "auroc"), _get(s, "augrc")
        N["augrc_oracle"] = N.get("augrc_oracle") or _get(s, "augrc_oracle")
    acc = L["acceptance"]
    N["threshold"] = acc.get("threshold") if acc else None
    N["threshold_known"] = acc is not None
    N["accept_target"] = acc.get("target") if acc else None
    N["accept_coverage"] = acc.get("coverage") if acc else None
    N["accept_fail"] = acc.get("accepted_failure_rate") if acc else None
    N["accept_yield"] = acc.get("reliable_yield") if acc else None
    cal = L["calibration"]
    c = _row(cal, detector=d, scope="main-method") if d else None
    N["ece"], N["brier"] = _get(c, "ece"), _get(c, "brier")
    cc = _row(L["columns"], detector=d) if d else None
    N["col_ece"], N["col_bound_cov"] = _get(cc, "ece"), _get(cc, "bound_coverage")
    off = L["official"]
    yields = None
    if off and m and f"{m}+{d}" in off:
        yields = [(c["requested_coverage"], c["reliable_yield"], c["accepted_failure_rate"])
                  for c in off[f"{m}+{d}"]["selective"]]
    N["official_yields"] = yields

    # ---- transfer
    E = r["experimental"]
    exp_rows = []
    if E["full"] is not None and d:
        for meth in ENHANCER_NAMES:
            a = _row(E["full"], method=meth, detector=d)
            if a is not None:
                exp_rows.append((meth, _get(a, "f1"), _get(_row(E["full"], method=meth, detector="plseg"), "f1")))
        N["exp_source"] = "results"
        N["exp_detector"] = d
    else:
        exp_rows = list(MEASURED_EXPERIMENTAL)
        N["exp_source"] = "solution"
        N["exp_detector"] = "v1"
    N["exp_table"] = exp_rows
    W = r["wei"]
    wm = _row(W["full"], method=m, detector=d) if m else None
    wr = _row(W["full"], method="raw", detector=d) if d else None
    N["wei_main_f1"], N["wei_raw_f1"] = _get(wm, "f1"), _get(wr, "f1")
    N["wei_n"] = int(_get(wm, "n_images")) if wm is not None else None
    ws = _row(W["selective"], method=m, detector=d, signal="conf_model") if m else None
    N["wei_auroc"] = _get(ws, "auroc")
    # Wei: intervals, the best fixed-detector enhancer, guarded confidence and the official 25 % point
    N["wei_main_ci"] = (_get(wm, "f1_lo"), _get(wm, "f1_hi"))
    N["wei_main_fail"] = _get(wm, "failure_rate")
    wf = W["full"]
    best = None
    if wf is not None and d:
        fd = wf[wf.detector == d].sort_values("f1", ascending=False)
        best = fd.iloc[0] if len(fd) else None
    N["wei_best_method"] = str(best.method) if best is not None else None
    N["wei_best_f1"] = _get(best, "f1")
    N["wei_auroc_guarded"] = _get(_row(W["selective"], method=m, detector=d, signal="conf"), "auroc") if m else None
    woff = W["official"]
    N["wei_fail_25"] = next((c["accepted_failure_rate"] for c in woff[f"{m}+{d}"]["selective"]
                             if abs(c["requested_coverage"] - 0.25) < 1e-9), None) \
        if woff and m and f"{m}+{d}" in woff else None
    _run1_extras(N, r, results, m, d)
    N["figures"] = {k: results / "figures" / f"{k}.png" for k in
                    ("fig1_enhancement", "fig2_trust", "fig3_maps", "fig4_transfer")}
    N["figures"] = {k: p for k, p in N["figures"].items() if p.exists()}
    return N


def missing(N: dict) -> list[str]:
    """What the deliverables still show as pending."""
    out = []
    if not N["frozen"]:
        out.append("results/freeze.json (develop stage): main track and acceptance threshold")
    if not N["have_ladder"]:
        out.append("results/ladder/ (evaluate stage): enhancer comparison, attribution, trust scores")
    if N["exp_source"] != "results":
        out.append("results/experimental/ (transfer stage): experimental table uses the SOLUTION.md numbers")
    if N["wei_main_f1"] is None:
        out.append("results/wei/ (transfer stage): Wei transfer")
    if not N["figures"]:
        out.append("results/figures/ (report stage): fig1-fig4")
    return out


def _csv(path):
    import pandas as pd
    return pd.read_csv(path) if path.exists() else None


def _run1_extras(N, r, results, m, d):
    """Tables of the full run that the first builder did not use."""
    L = results / "ladder"
    # attribution in percent of reference columns (written by the run's report step)
    pct = _csv(L / "attribution_v1_percent_of_reference_columns.csv")
    N["attribution_pct"] = pct.to_dict("records") if pct is not None else None
    N["fp_raw_pct"] = float(pct.fp_raw.iloc[0]) if pct is not None else None
    # bias / spread against the Cramer-Rao bound
    bv = _csv(L / "bias_variance_summary.csv")
    N["crlb"] = bv.to_dict("records") if bv is not None else None
    # learned track and per-track trust
    full = r["ladder"]["full"]
    sel = r["ladder"]["selective"]
    tracks = [("raw", "v1"), ("gauss", "v1"), (m, d), ("raw", "heat"), ("raw", "plseg")] if m else []
    rows, seen = [], set()
    for meth, det in tracks:
        if (meth, det) in seen:
            continue
        seen.add((meth, det))
        f = _row(full, method=meth, detector=det)
        c = _row(sel, method=meth, detector=det, signal="conf_model")
        s = _row(sel, method=meth, detector=det, signal="score_median")
        rows.append(dict(method=meth, detector=det, f1=_get(f, "f1"), lo=_get(f, "f1_lo"), hi=_get(f, "f1_hi"),
                         err=_get(f, "mean_error_px"), fail=_get(f, "failure_rate"), auroc=_get(c, "auroc"),
                         auroc_starter=_get(s, "auroc"), augrc=_get(c, "augrc"), augrc_oracle=_get(c, "augrc_oracle"),
                         augrc_starter=_get(s, "augrc")))
    N["tracks"] = rows
    cal = r["ladder"]["calibration"]
    N["ece_pooled"] = {det: _get(_row(cal, detector=det, scope="pooled"), "ece") for det in ("v1", "heat", "plseg")}
    off = r["ladder"]["official"]
    N["raw_yields"] = ([(c["requested_coverage"], c["reliable_yield"], c["accepted_failure_rate"])
                        for c in off["raw+v1"]["selective"]] if off and "raw+v1" in off else None)
    # experimental: full table with intervals, strict tolerance, annotation floor
    E = results / "experimental"
    ef = _csv(E / "full_coverage.csv")
    tol = _csv(E / "tolerance_sweep.csv")
    exp = []
    for meth, det in [("raw", "v1"), (m, d), ("gauss", "v1"), ("bm3d", "v1"), ("raw", "plseg"), ("raw", "heat")]:
        f = _row(ef, method=meth, detector=det)
        if f is None:
            continue
        t = _row(tol, method=meth, detector=det, tolerance_px=0.5)
        exp.append(dict(method=meth, detector=det, f1=_get(f, "f1"), lo=_get(f, "f1_lo"), hi=_get(f, "f1_hi"),
                        err=_get(f, "mean_error_px"), f1_05=_get(t, "f1")))
    N["exp_tracks"] = exp
    fl = _csv(E / "annotation_floor.csv")
    N["annotation_floor"] = float(fl.median_ref_to_fit_px.median()) if fl is not None else None
    v2 = _row(ef, method="raw", detector="v2")
    N["exp_v2_raw_f1"] = _get(v2, "f1")
    N["run_label"] = results.name
