"""Task 3 live analyses (D-041): every number in docs/task3_explore.md sections 3-5 and the off-grid
stretch goal comes from this script, run against C's CascadeMatcher.infer_diagnostics on main.

    ./.venv/bin/python scripts/task3_live.py            # ~ a few minutes on an M1
    ./.venv/bin/python scripts/task3_live.py --skip-offgrid

Writes docs/d_task3_live.json (small, committed: the record the writeup quotes) and prints a summary.
Sections:
  fits          fit_experiment() on the 5 validated panels (free + pinned 0.05 nu, D-039 rules)
  fig1d         oh2021/fig1d must come back as a clean 'unfit' (NoFitError), not a crash
  consistency   consistency_check() (intra-device Wong pair + cross-device Wong vs Oh)
  qmc_matcher   QMC #2 (cascade_plot_2, rendered cleanly as the f channel) through C's matcher
  j1_features   B's prepare_real + features(): real map on fitted axes vs rendered best-fit cascade
  j1_ablation   energy-window masks (C's 2D true-exclusion pixel_mask, 1D in E), pinned refit + fixed axes
  offgrid       86 vs 92 cascades (6 packed 11.6 K sweeps at 1.12-1.16 deg from runs/offgrid_hf); skipped
                with a message when runs/ is absent (gitignored solver output)
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import Grid, make_pseudo, nuisance_off
from cascade_hunters._pseudoexp import TheoryCascade

from ch_team import realdata as rd
from ch_team.features import features, prepare_real
from ch_team.inference import CascadeMatcher, NoFitError, _get_matcher, canonical_grid, load_extra_npz
from ch_team.interfaces import AxisFit
from ch_team.simulate import GRID, MAX_NU_GAP

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "d_task3_live.json"
OFFGRID_DIR = ROOT / "runs" / "offgrid_hf" / "theory" / "ipt"
MAIN4 = (("wong2020", "fig1c_low_res"), ("oh2021", "fig1c"), ("choi2021natphys", "fig4a"), ("zhang2026", "fig1b"))
VALIDATED = tuple((d, p) for d, ps in rd.VALIDATED_PANELS.items() for p in ps)
AXES = ("v_cnp", "dv_per_nu", "c_nl", "de0", "gamma_tip")

_spec = importlib.util.spec_from_file_location("b_fit_residuals", ROOT / "scripts" / "b_fit_residuals.py")
bfr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bfr)          # B's data_map / residuals: the same extraction as task1_compare.md


class MatcherBackend:
    """realdata backend bound to one CascadeMatcher (86 shipped, or 86 + extra cascades)."""
    NoFitError = NoFitError

    def __init__(self, matcher):
        self.m = matcher

    def infer_diagnostics(self, pe, **kw):
        return self.m.infer_diagnostics(pe, **kw)


def _r(x, n=4):
    return None if x is None else round(float(x), n)


def panel_summary(r):
    """JSON-safe view of one fit_experiment panel result."""
    out = dict(status=r["status"], label=r["label"], primary=r["primary"], flags=r["flags"],
               axis_sensitive=r["axis_sensitive"], theta_axis_sensitive=r["theta_axis_sensitive"],
               unfit_why=r.get("unfit_why"), refused_why=r.get("refused_why"),
               blind_verdicts=r["blind_verdicts"], post_fit_check=r["post_fit_check"], fits={})
    for mode, f in (r["fits"] or {}).items():
        if f is None:
            out["fits"][mode] = None
            continue
        out["fits"][mode] = dict(theta=f["theta"], eps=f["eps"], w0w1=f["w0w1"], cascade=f["cascade"],
                                 r_star=_r(f.get("r_star")), at_bound=f.get("at_bound"),
                                 max_p=_r(f.get("max_p")), top3=[(n, _r(p)) for n, p in f.get("top3", [])],
                                 axes={k: _r(v) for k, v in (f.get("axes") or {}).items()})
    return out


def fmt_fit(f):
    if f is None:
        return "unfit"
    return (f"({f['theta']:.2f}, {f['eps']:g}, {f['w0w1']:g}) r*={f['r_star']:.3f} max_p={f['max_p']:.3f} "
            f"at_bound={','.join(f['at_bound']) or '-'} top3={[(n, round(p, 3)) for n, p in f['top3']]}")


# ----------------------------------------------------------------------------- sections
def run_fits(bias, backend):
    res = {}
    for ds, p in VALIDATED:
        res[f"{ds}/{p}"] = panel_summary(rd.fit_experiment(ds, p, bias, backend)["panels"][p])
    return res


def run_fig1d(bias, backend):
    out = rd.fit_experiment("oh2021", "fig1d", bias, backend)
    return dict(dataset_status=out["status"], **panel_summary(out["panels"]["fig1d"]))


def run_consistency(bias, backend):
    c = rd.consistency_check(bias, backend)
    return dict(pairs=c["pairs"])


def qmc_pe():
    """QMC #2 total A rendered as the f channel on the pseudo-experiment grid, no nuisance, no noise."""
    nu, w, A = rd._load_qmc_file(rd.QMC_REF)
    cas = TheoryCascade(w, nu, A, np.zeros_like(A), {})
    pe = make_pseudo(cas, nuisance_off(), Grid.like(GRID), np.random.default_rng(0),
                     max_nu_gap=MAX_NU_GAP, noise=False)
    return pe


def run_qmc_matcher(matcher):
    pe = qmc_pe()
    out = dict(true_point=rd.QMC_POINT, note="QMC #2 A_tot rendered as the f channel (like qmc_baseline_check)")
    for mode, kw in (("free", {}), ("pinned", dict(dv_rel_tol=0.01, vcnp_tol=0.05 * 9.5))):
        pred, ax, diag = matcher.infer_diagnostics(pe, **kw)
        ranked = sorted(pred.posterior.items(), key=lambda kv: kv[1], reverse=True)
        out[mode] = dict(theta=pred.theta, eps=pred.eps, w0w1=pred.w0w1, cascade=pred.cascade,
                         r_star=_r(diag["r_star"]), at_bound=diag["at_bound"], max_p=_r(ranked[0][1]),
                         top3=[(n, _r(p)) for n, p in ranked[:3]],
                         eps_mass_ge9=_r(sum(p for n, p in ranked if float(n.split("eps")[1]) >= 9)),
                         axes={k: _r(getattr(ax, k)) for k in AXES})
    b = rd.qmc_baseline_check()
    out["baseline"] = dict(best=b["best"], twin_ranks=b["twin_ranks"])
    return out


def render_cascade(cas):
    """Undistorted render of a TheoryCascade -> prepare_real (B's theory_map, for any cascade object)."""
    pe = make_pseudo(cas, nuisance_off(), Grid.like(GRID), np.random.default_rng(0),
                     max_nu_gap=MAX_NU_GAP, noise=False)
    return prepare_real(pe["didv"], pe["bias"], AxisFit().nu(pe["gate"]))


def _parts(f):
    return dict(pinned_windows=[dict(center_nu=_r(w["center_nu"], 3), width=_r(w["width"], 3))
                                for w in f.parts["pinned_windows"]],
                resets=[dict(nu=_r(z["nu"], 3), top_mV=_r(z["top_mV"], 2), bottom_mV=_r(z["bottom_mV"], 2))
                        for z in f.parts["resets"]])


def run_j1_features(fits, panels=VALIDATED, extra=None):
    out = {}
    for ds, p in panels:
        key = f"{ds}/{p}"
        f = fits[key]["fits"]["pinned"]
        v0, dv = rd.calibration(ch.load_experiment(ds, p)["panel_meta"])
        row = dict(dataset=ds, panel=p, v_cnp_nom=v0, dv_per_nu_nom=dv, **f["axes"])
        cas = extra[f["cascade"]] if extra and f["cascade"] in extra else ch.load_theory(f["cascade"])
        ft = features(*render_cascade(cas))
        rec = dict(cascade=f["cascade"], theory=_parts(ft))
        for mode in ("fitted", "authors"):
            fd = features(*bfr.data_map(row, mode))
            rec[mode] = dict(residuals={k: (_r(v, 3) if isinstance(v, float) else v)
                                        for k, v in bfr.residuals(fd, ft).items()}, data=_parts(fd))
        out[key] = rec
    return out


def energy_masks():
    E, _ = canonical_grid()
    a = np.abs(E)
    return {"only_E_le_10": a <= 10.0, "only_E_gt_10": a > 10.0, "hide_phonon_22": a > 22.0}


def run_j1_ablation(fits, matcher):
    masks, out = energy_masks(), {}
    for ds, p in MAIN4:
        key = f"{ds}/{p}"
        pe = rd.build_pe(ds, p)
        kw = rd.pin_kwargs(pe["panel_meta"])
        base_pred, base_ax, base_diag = matcher.infer_diagnostics(pe, **kw)
        base_mp = max(base_pred.posterior.values())
        names = ["only_E_le_10", "only_E_gt_10"] + (["hide_phonon_22"] if ds == "zhang2026" else [])
        rec = dict(base=dict(theta=base_pred.theta, eps=base_pred.eps, w0w1=base_pred.w0w1,
                             cascade=base_pred.cascade, r_star=_r(base_diag["r_star"]), max_p=_r(base_mp)))
        for arm in ("refit", "fixed"):
            for mn in names:
                k2 = dict(kw, pixel_mask=masks[mn])
                if arm == "fixed":
                    k2["fixed_axes"] = base_ax
                try:
                    pr, ax, dg = matcher.infer_diagnostics(pe, **k2)
                except NoFitError as err:
                    rec[f"{arm}:{mn}"] = dict(status="unfit", why=str(err))
                    continue
                mp = max(pr.posterior.values())
                rec[f"{arm}:{mn}"] = dict(
                    status="ok", kept_frac=_r(dg["kept_frac"], 3), theta=pr.theta, eps=pr.eps, w0w1=pr.w0w1,
                    cascade=pr.cascade, d_theta=_r(pr.theta - base_pred.theta, 3), d_eps=_r(pr.eps - base_pred.eps, 2),
                    d_r_star=_r(dg["r_star"] - base_diag["r_star"]), d_max_p=_r(mp - base_mp),
                    top1_changed=pr.cascade != base_pred.cascade, at_bound=dg["at_bound"])
        out[key] = rec
    return out


def run_offgrid(bias, m86):
    paths = sorted(glob.glob(str(OFFGRID_DIR / "th*.npz")))
    if len(paths) != 6:
        return dict(skipped=f"expected 6 packed cascades in {OFFGRID_DIR}, found {len(paths)} (runs/ is gitignored)")
    m92 = CascadeMatcher(extra_cascades=paths)
    b92 = MatcherBackend(m92)
    out = dict(n_cascades=m92.n_cas, extra=[Path(p).stem for p in paths], panels={})
    for ds, p in (("oh2021", "fig1c"), ("wong2020", "fig1c_low_res"), ("choi2021natphys", "fig4a")):
        r86 = panel_summary(rd.fit_experiment(ds, p, bias, MatcherBackend(m86))["panels"][p])
        r92 = panel_summary(rd.fit_experiment(ds, p, bias, b92)["panels"][p])
        drift = {mode: dict(theta=_r(r92["fits"][mode]["theta"] - r86["fits"][mode]["theta"], 3),
                            eps=_r(r92["fits"][mode]["eps"] - r86["fits"][mode]["eps"], 2),
                            cascade_changed=r92["fits"][mode]["cascade"] != r86["fits"][mode]["cascade"])
                 for mode in ("free", "pinned")}
        mass_off = {mode: _r(sum(prob for n, prob in m92_post(m92, ds, p, mode).items() if n in out["extra"]))
                    for mode in ("free", "pinned")}
        out["panels"][f"{ds}/{p}"] = {"86": r86, "92": r92, "drift": drift, "posterior_mass_offgrid": mass_off}
    out["oh_edge_checks"] = oh_edge_checks(paths, m92, m86)
    return out, m92


def oh_edge_checks(paths, m92, m86):
    """Is Oh's jump to the 1.16 deg edge an artefact? (a) hide |nu| > 3.5 (the 1.16 sweeps stop at 3.6),
    (b) drop 1.16 from the library, (c) keep only 1.12. Pinned axes throughout."""
    E, nu = canonical_grid()
    nu_mask = np.broadcast_to(np.abs(nu)[None, :] <= 3.5, (len(E), len(nu))).copy()
    pe = rd.build_pe("oh2021", "fig1c")
    kw = rd.pin_kwargs(pe["panel_meta"])
    libs = {"86": m86, "92": m92,
            "90_no_1.16": CascadeMatcher(extra_cascades=[q for q in paths if "th1.16" not in q]),
            "88_only_1.12": CascadeMatcher(extra_cascades=[q for q in paths if "th1.12" in q])}
    out = {}
    for name, m in libs.items():
        for lab, extra in (("pinned", {}), ("pinned_nu_le_3.5", dict(pixel_mask=nu_mask))):
            pr, _, dg = m.infer_diagnostics(pe, **kw, **extra)
            top = sorted(pr.posterior.items(), key=lambda kv: -kv[1])[:3]
            out[f"{name}:{lab}"] = dict(theta=pr.theta, eps=pr.eps, w0w1=pr.w0w1, r_star=_r(dg["r_star"]),
                                        at_bound=dg["at_bound"], top3=[(n, _r(q, 3)) for n, q in top])
    return out


def m92_post(m92, ds, p, mode):
    pe = rd.build_pe(ds, p)
    kw = {} if mode == "free" else rd.pin_kwargs(pe["panel_meta"])
    return m92.infer_diagnostics(pe, **kw)[0].posterior


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-offgrid", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    bias = rd.qmc_bias()
    m86 = _get_matcher()
    be = MatcherBackend(m86)
    res = dict(generated=time.strftime("%Y-%m-%d %H:%M"), backend="ch_team.inference.CascadeMatcher.infer_diagnostics",
               qmc_bias=dict(censored=bias["censored"], eps_bias=bias["eps_bias"]))

    res["fits"] = run_fits(bias, be)
    print(f"\n== fits (pinned primary) [{time.time() - t0:.0f}s]")
    for k, r in res["fits"].items():
        print(f"{k:28s} free   {fmt_fit(r['fits']['free'])}")
        print(f"{'':28s} pinned {fmt_fit(r['fits']['pinned'])}")
        print(f"{'':28s} theta_axis_sensitive={r['theta_axis_sensitive']} theta verdict="
              f"{r['blind_verdicts']['theta']['verdict']}/{r['blind_verdicts']['theta']['kinds']} "
              f"post_fit={r['post_fit_check']['status']} delta={r['post_fit_check']['delta']}")

    res["fig1d"] = run_fig1d(bias, be)
    print(f"\n== oh2021/fig1d: dataset {res['fig1d']['dataset_status']}, panel {res['fig1d']['status']}: "
          f"{res['fig1d']['refused_why']}")

    res["consistency"] = run_consistency(bias, be)
    print("\n== consistency")
    for k, v in res["consistency"]["pairs"].items():
        print(f"{k:50s} {v['kind']:32s} {v.get('summary', v.get('status'))} "
              f"dtheta={v.get('per_parameter', {}).get('theta', {}).get('delta')}")

    res["qmc_matcher"] = run_qmc_matcher(m86)
    q = res["qmc_matcher"]
    print(f"\n== QMC #2 through C's matcher (truth theta 1.05, eps 6, w0w1 0.8) [{time.time() - t0:.0f}s]")
    for mode in ("free", "pinned"):
        print(f"{mode:6s} {fmt_fit(q[mode])} P(eps>=9)={q[mode]['eps_mass_ge9']}")
    print("Baseline:", q["baseline"]["best"])

    res["j1_features"] = run_j1_features(res["fits"])
    print(f"\n== J1 features (B's prepare_real + features, fitted axes) [{time.time() - t0:.0f}s]")
    for k, v in res["j1_features"].items():
        rf, ra = v["fitted"]["residuals"], v["authors"]["residuals"]
        print(f"{k:28s} {v['cascade']:24s} fitted: win {rf['win_matched']}/{rf['win_data']} dW {rf['win_width_diff']} "
              f"(data {rf['win_width_data_median']} vs IPT {rf['win_width_theory_median']}), resets "
              f"{rf['reset_matched']}/{rf['reset_data']} shift {rf['reset_shift']}, top {rf['top_diff_mV']} mV | "
              f"authors: dW {ra['win_width_diff']} resets {ra['reset_matched']}/{ra['reset_data']} shift {ra['reset_shift']}")

    res["j1_ablation"] = run_j1_ablation(res["fits"], m86)
    print(f"\n== J1 energy-window ablation (pinned axes) [{time.time() - t0:.0f}s]")
    for k, v in res["j1_ablation"].items():
        print(f"{k:28s} base {v['base']}")
        for m, x in v.items():
            if m != "base":
                print(f"{'':28s} {m:22s} {x}")

    if a.skip_offgrid:
        res["offgrid"] = dict(skipped="--skip-offgrid")
    else:
        got = run_offgrid(bias, m86)
        if isinstance(got, dict):
            res["offgrid"] = got
            print("\n== off-grid:", got["skipped"])
        else:
            res["offgrid"], m92 = got
            print(f"\n== off-grid: 86 vs {res['offgrid']['n_cascades']} cascades [{time.time() - t0:.0f}s]")
            for k, v in res["offgrid"]["panels"].items():
                for mode in ("free", "pinned"):
                    print(f"{k:28s} {mode:6s} 86: {fmt_fit(v['86']['fits'][mode])}")
                    print(f"{'':28s} {'':6s} 92: {fmt_fit(v['92']['fits'][mode])}")
                print(f"{'':28s} drift {v['drift']} offgrid mass {v['posterior_mass_offgrid']}")
                print(f"{'':28s} 92 verdict theta {v['92']['blind_verdicts']['theta']['kinds']}, post-fit "
                      f"{v['92']['post_fit_check']}")
            extra = {Path(p).stem: load_extra_npz(p)[1] for p in sorted(glob.glob(str(OFFGRID_DIR / "th*.npz")))}
            oh92 = {"oh2021/fig1c": res["offgrid"]["panels"]["oh2021/fig1c"]["92"]}
            res["offgrid"]["j1_features_oh92"] = run_j1_features(oh92, (("oh2021", "fig1c"),), extra)
            print("oh 92 J1:", res["offgrid"]["j1_features_oh92"]["oh2021/fig1c"]["fitted"]["residuals"])
            print("Oh edge checks (pinned):")
            for k, v in res["offgrid"]["oh_edge_checks"].items():
                print(f"  {k:28s} ({v['theta']:.2f}, {v['eps']:g}, {v['w0w1']:g}) r*={v['r_star']} "
                      f"at_bound={v['at_bound']} top3={v['top3']}")

    res["elapsed_s"] = round(time.time() - t0)
    OUT.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(f"\nwrote {OUT.relative_to(ROOT)} in {res['elapsed_s']} s")


if __name__ == "__main__":
    main()
