"""Per-sample table: best match + where the theory fails. Lab log entries 30-31.

    PYTHONPATH=src python scripts/a_sample_table.py

One row per real STM gate map (also results/real_samples_a.csv, with a |V_b| <= 40 mV refit per row, entry 41): C's best match (C's CascadeMatcher, read-only at origin/c/inference
d6e6046), A's data-derived calibration and tip gating (realaxes), sample conditions quoted from the
papers, and misfit flags. Rules (calibration choice, tolerances, off-grid control) fixed in entry 30.
The authors' angle is shown only next to the finished fit. Writes runs/sample_table.md (git-ignored).
Unconverted maps are read from scratch folders outside the repo and never committed.
"""
import copy, csv, sys, importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home()

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod

tmod = _load("real_choi_temperature", ROOT / "scripts" / "real_choi_temperature.py")   # registers ch_team.realaxes
ohb = _load("real_oh_device_b", ROOT / "scripts" / "real_oh_device_b.py")
ra = sys.modules["ch_team.realaxes"]
import cascade_hunters as ch
from cascade_hunters.io import theory_index
from ch_team.inference import CascadeMatcher, NoFitError        # C's, read-only

TOL_DV, TOL_VC = 0.01, 0.5                                       # C's real-data mode (entry 19)
GRID = {k: sorted({r[k] for r in theory_index()}) for k in ("theta", "eps", "w0w1")}
WONG_ZEN = HOME / "ch-data-scout" / "wong2020"
CHOI_WORK = HOME / "ch-data-scout" / "choi2021" / "extracted"
OH_F = HOME / "ch-data-scout" / "oh2021_zenodo" / "fig1f"

# Conditions quoted from the papers (verified against arXiv text in entry 25 unless marked).
COND = {  # key: (device, site, T [K], B [T], strain, authors' theta, partial range?)
    "wong fig1c_low_res":  ("Wong A = Oh B", "AA", 6, 0, "0.1 %", 1.06, False),
    "wong fig1c_high_res": ("Wong A = Oh B", "AA", 6, 0, "0.1 %", 1.06, True),
    "wong fig3a":          ("Wong B", "AB", 6, 0, "0.2 %", 1.05, False),
    "wong fig3b":          ("Wong B", "AB", 6, 9, "0.2 %", 1.05, False),
    "oh fig1c":            ("Oh A", "AA", 0.25, 0, "0.4 %", 1.13, False),
    "oh fig1d":            ("Oh A", "AA", 0.2, 0, "0.4 %", 1.13, True),
    "oh fig1f":            ("Oh B = Wong A", "AA", 0.2, 0, "0.1 %", 1.06, True),
    "choi fig4a":          ("Choi", "AB", 0.4, 0, "< 0.3 % (region)", 1.06, False),
    "choi fig4f":          ("Choi", "?", 2, 0, "< 0.3 % (region)", 1.07, True),
    "choi fig4g":          ("Choi", "?", 7, 0, "< 0.3 % (region)", 1.07, False),
    "choi fig4h":          ("Choi", "?", 9.5, 0, "< 0.3 % (region)", 1.07, False),
    "choi fig4i":          ("Choi", "?", 20, 0, "< 0.3 % (region)", 1.07, False),
    "wong ext4b":          ("Wong A = Oh B", "AA", 6, 0, "0.2 %", 1.21, False),
    "wong ext4a":          ("Wong B", "AA", 6, 0, "0.3 %", 0.85, False),
}


def cal(v_cnp, dv):
    return {"gate_to_filling": {"V_g_cnp": float(v_cnp), "V_per_nu": float(dv)}}


def panels():
    """Yield (key, pe, calibration label, A axis or None, A tip or None, tolerances)."""
    for ds, p, key in (("wong2020", "fig1c_low_res", "wong fig1c_low_res"), ("wong2020", "fig1c_high_res", "wong fig1c_high_res"),
                       ("wong2020", "fig3a", "wong fig3a"), ("wong2020", "fig3b", "wong fig3b"),
                       ("oh2021", "fig1c", "oh fig1c"), ("oh2021", "fig1d", "oh fig1d"),
                       ("choi2021natphys", "fig4a", "choi fig4a")):
        e = ch.load_experiment(ds, p)
        pe = {k: np.asarray(e[k]) for k in ("bias", "gate", "didv")}
        a = ra.fit_gate_axis(pe)
        if a.verdict in ("supported", "provisional"):
            pe["panel_meta"] = cal(a.v_cnp, a.dv_per_nu); lab = f"A ({a.verdict})"
        else:
            g = e["panel_meta"]["gate_to_filling"]
            pe["panel_meta"] = cal(g.get("V_g_cnp", g.get("V_g_cnp_at_Vb0", 0.0)), g["V_per_nu"]); lab = "organisers'"
            a = None
        yield key, pe, lab, a, (ra.fit_tip_gating(pe, a) if a else None), (TOL_DV, TOL_VC)
    # Oh Fig. 1f: Device B = Wong Device A; Wong A's data-derived calibration (entry 25)
    w = ch.load_experiment("wong2020", "fig1c_low_res"); aw = ra.fit_gate_axis(w)
    b, g, D = ohb.load(OH_F)
    yield "oh fig1f", dict(bias=b, gate=g, didv=D, panel_meta=cal(aw.v_cnp, aw.dv_per_nu)), "Wong A (A, other cooldown)", None, None, (TOL_DV, TOL_VC)
    # Choi Fig. 4f-i: entry-29 settings exactly
    for f in ("Fig4f", "Fig4g", "Fig4h", "Fig4i"):
        pe = tmod.window(tmod.rc.load_folder(CHOI_WORK / "Fig4" / f))
        m = copy.deepcopy(ch.load_experiment("choi2021natphys", "fig4a")["panel_meta"]); m["gate_to_filling"]["V_per_nu"] = tmod.DV
        pe["panel_meta"] = m
        yield f"choi {f.lower()}", pe, "entry 29 (4a, theta^2-scaled)", None, None, (tmod.TOL_DV, tmod.TOL_VC)
    # Wong Ext. Data Fig. 4 (Zenodo 3653524, md5s as in real_twist_scaling.py)
    for s, key in (("4b", "wong ext4b"), ("4a", "wong ext4a")):
        pe = dict(bias=1000 * np.loadtxt(WONG_ZEN / f"ext_fig_{s}_bias"), gate=np.loadtxt(WONG_ZEN / f"ext_fig_{s}_gate"),
                  didv=np.loadtxt(WONG_ZEN / f"ext_fig_{s}_didv"))
        a = ra.fit_gate_axis(pe)
        if a.verdict in ("supported", "provisional"):
            pe["panel_meta"] = cal(a.v_cnp, a.dv_per_nu); lab = f"A ({a.verdict})"
            t = ra.fit_tip_gating(pe, a)
        else:                                                       # entry 30: not blind, flagged
            gm = pe["gate"]; pe["panel_meta"] = cal(0.5 * (gm.min() + gm.max()), 9.79 * (0.85 / 1.05) ** 2)
            lab = "Wong B x (0.85/1.05)^2 - NOT BLIND"; a = t = None
        yield key, pe, lab, a, t, (TOL_DV, TOL_VC)


def fit(M, pe, tol):
    try:
        pr, ax, diag = M.infer_diagnostics(pe, dv_rel_tol=tol[0], vcnp_tol=tol[1])
    except NoFitError:                                              # C's matcher found no usable axis window
        return None
    r_star = diag["r_star"]
    v0 = pe["panel_meta"]["gate_to_filling"]["V_g_cnp"]; dv0 = pe["panel_meta"]["gate_to_filling"]["V_per_nu"]
    edges = [n for n, v in (("theta", pr.theta), ("eps", pr.eps), ("w0w1", pr.w0w1))
             if np.isclose(v, GRID[n][0]) or np.isclose(v, GRID[n][-1])]
    if abs(ax.gamma_tip) >= 2.45: edges.append("gamma_tip")
    if abs(ax.dv_per_nu / dv0 - 1) >= 0.98 * tol[0]: edges.append("dv")
    if abs(ax.v_cnp - v0) >= 0.98 * tol[1]: edges.append("v_cnp")
    maxp = max(pr.posterior.values()) if pr.posterior else float("nan")
    return pr, ax, r_star, maxp, edges


def note(key, edges, deshear_gamma=None):
    dev, site, T, B, strain, th_auth, partial = COND[key]
    out = []
    if B > 0: out.append("B = 9 T: outside the model (0 T)")
    if not (GRID["theta"][0] - 1e-9 <= th_auth <= GRID["theta"][-1] + 1e-9): out.append("authors' angle off-grid")
    if T < 5: out.append(f"T = {T:g} K, below the ~10 K ordering scale: match quality drops at low T (log 29)")
    if "gamma_tip" in edges: out.append("gamma_tip at bound: misspecified (log 19)")
    if "eps" in edges: out.append("eps at grid edge: absorbs missing physics (strain/screening, log 25)")
    if "w0w1" in edges: out.append("w0/w1 at grid edge")
    if strain.startswith("0.4") or strain.startswith("0.3"): out.append(f"strain {strain}: not in the model")
    if partial: out.append("partial filling range: axes weakly constrained")
    if site == "AB": out.append("AB site: remote-band weight, f-electron DMFT less direct")
    return "; ".join(out) or "none flagged"


CSV_COLS = ["sample", "variant", "device", "site", "T_K", "B_T", "strain", "calibration",
            "theta_full", "eps_full", "w0w1_full", "r_star_full", "max_p_full", "at_edge_full",
            "theta_40mV", "eps_40mV", "w0w1_40mV", "r_star_40mV", "theta_authors_check_only", "flags"]


def crop40(pe):
    """|V_b| <= 40 mV, the common window of entry 38 (eps depends on the window)."""
    rows = np.abs(pe["bias"]) <= 40.0 + 1e-9
    return dict(bias=pe["bias"][rows], gate=pe["gate"], didv=pe["didv"][rows], panel_meta=pe["panel_meta"])


def csv_row(M, key, variant, lab, pe, tol, res):
    dev, site, T, B, strain, th_auth, partial = COND[key]
    r40 = fit(M, crop40(pe), tol)
    f = lambda v, fmt: "" if v is None else format(v, fmt)
    pr, _, r, mp, edges = res if res is not None else (None, None, None, None, [])
    flags = note(key, edges) if res is not None else "no fit: gate window too narrow for C's axis search"
    return dict(sample=key, variant=variant, device=dev, site=site, T_K=T, B_T=B, strain=strain, calibration=lab,
                theta_full=f(pr and pr.theta, ".2f"), eps_full=f(pr and pr.eps, "g"), w0w1_full=f(pr and pr.w0w1, ".1f"),
                r_star_full=f(r, ".3f"), max_p_full=f(mp, ".2f"), at_edge_full=" ".join(edges),
                theta_40mV=f(r40 and r40[0].theta, ".2f"), eps_40mV=f(r40 and r40[0].eps, "g"),
                w0w1_40mV=f(r40 and r40[0].w0w1, ".1f"), r_star_40mV=f(r40 and r40[2], ".3f"),
                theta_authors_check_only=th_auth, flags=flags)


def main():
    M = CascadeMatcher()
    rows_csv = []
    lines = ["| sample | device / site | T, B | strain | calibration | best match theta (authors) | eps | w0/w1 | max_p | r* | at edge / bound | where the theory fails (flags) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ctrl = {}
    for key, pe, lab, a, t, tol in panels():
        dev, site, T, B, strain, th_auth, partial = COND[key]
        res = fit(M, pe, tol)
        if res is None:
            row = (f"| {key} | {dev} / {site} | {T:g} K, {B:g} T | {strain} | {lab} | no fit ({th_auth:.2f}) | - | - | - | - | - | "
                   f"C's matcher returns no candidate: gate window too narrow for its axis search |")
            lines.append(row); print(row, flush=True)
            if key in ("wong ext4b", "wong ext4a"): ctrl[key] = (float("nan"), th_auth)
            rows_csv.append(csv_row(M, key, "as measured", lab, pe, tol, None))
            continue
        pr, ax, r, mp, edges = res
        if key in ("wong ext4b", "wong ext4a"): ctrl[key] = (pr.theta, th_auth)
        row = (f"| {key} | {dev} / {site} | {T:g} K, {B:g} T | {strain} | {lab} | {pr.theta:.2f} ({th_auth:.2f}) | {pr.eps:g} | "
               f"{pr.w0w1:.1f} | {mp:.2f} | {r:.3f} | {', '.join(edges) or '-'} | {note(key, edges)} |")
        lines.append(row); print(row, flush=True)
        rows_csv.append(csv_row(M, key, "as measured", lab, pe, tol, res))
        if t is not None and t.verdict != "unresolved" and abs(t.kappa) > 2 * ra.KAPPA_FLOOR:
            pd = ra.deshear(pe, t.kappa); pd["panel_meta"] = pe["panel_meta"]
            res2 = fit(M, pd, tol)
            if res2 is None: continue
            pr2, ax2, r2, mp2, e2 = res2
            row = (f"| {key} + deshear (kappa {t.kappa:+.3f}) | {dev} / {site} | {T:g} K, {B:g} T | {strain} | {lab} | "
                   f"{pr2.theta:.2f} ({th_auth:.2f}) | {pr2.eps:g} | {pr2.w0w1:.1f} | {mp2:.2f} | {r2:.3f} | {', '.join(e2) or '-'} | "
                   f"{note(key, e2)} |")
            lines.append(row); print(row, flush=True)
            rows_csv.append(csv_row(M, key, f"tip gating removed (kappa {t.kappa:+.3f} V/mV)", lab, pd, tol, res2))
    t4b, t4a = ctrl["wong ext4b"][0], ctrl["wong ext4a"][0]
    ok = np.isclose(t4b, GRID["theta"][-1]) and np.isclose(t4a, GRID["theta"][0])
    verdict = (f"Off-grid control (entry 30): ext4b (1.21 deg) -> {t4b:.2f}, ext4a (0.85 deg) -> {t4a:.2f}; "
               f"VERDICT: {'PASS' if ok else 'FAIL'}")
    print(verdict)
    out = ROOT / "runs" / "sample_table.md"; out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n\n" + verdict + "\n")
    print(f"wrote {out}")
    out_csv = ROOT / "results" / "real_samples_a.csv"; out_csv.parent.mkdir(exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS); w.writeheader(); w.writerows(rows_csv)
    print(f"wrote {out_csv} ({len(rows_csv)} rows)")


if __name__ == "__main__":
    main()
