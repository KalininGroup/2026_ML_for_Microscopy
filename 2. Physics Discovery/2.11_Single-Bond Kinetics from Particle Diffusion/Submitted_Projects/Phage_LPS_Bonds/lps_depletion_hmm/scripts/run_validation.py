"""WP9 validation tables (07 § 12): bond events, posterior calibration, interval coverage.

Subcommands (each writes results/tables/validation_<name>.{csv,md}):

- ``events``: precision, recall, F1 and timing error of bond events (bondkin.events: unit
  changes between consecutive positions, matched within ±3 frames, same track and sign) on the
  three bond examples (truth: examples_bonds; prediction: the submitted v5 bonds, the
  per-position posterior mode) and on the 30 WP4 twins of those examples (fitted parameters, and
  true parameters as the decoder's ceiling). A Viterbi path (07 § 10) was not built: events come
  from the per-position decision that is submitted.
- ``reliability``: hit rate of the bond posterior's mode against its probability, in bins, on
  the three bond examples (v4 posteriors = the v5 bonds), and the expected calibration error.
- ``ablation``: bond share exact (organisers' score.py) of the HMM with parts of the model
  switched off, on the three bond examples and on one WP4 twin of each (seed T0): 1/k ladder
  (δ = 0) without the particle mobility scale (τ_D = 0.01), the measured ladder (δ of the
  particle, WP2) without and with the scale (τ_D = 0.133, = v1), and δ free per movie (v2–v5).
  The pair emission (bridge-mean step variance, 07 § 3.3) is part of the engine from v1 and is
  not ablated. Kinetics columns come from the score log (v0 → v5 on the kinetics examples).
- ``coverage``: share of twins whose true kon, kloss, kdig, koff lie inside the 90 % interval
  built as in production (run_hierarchy.answer: posterior quantiles over (L_ref, f), kon and
  kloss widened by the twins' spread), on twins not used to set that spread (the atlas, flat
  prior on f) — see the md for the exact set.
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import bondkin
from bondkin.constants import load_constants
from bondkin.events import event_metrics
from bondkin.fit import decode_movie, fit_movie, initial_guess
from bondkin.nuisance import estimate_nuisance
from bondkin.prep import prepare_movie, steps_from_tracks
from bondkin.provenance import code_version, now_utc
from bondkin.scoring import parse_bonds_output, run_score_py
from bondkin.submission import write_bonds_csv

TABLES = bondkin.REPO_ROOT / "results" / "tables"
TWIN = bondkin.REPO_ROOT / "data" / "interim" / "twin"
BOND_EXAMPLES = ("8PXAOX", "9HV39E", "BWPU3Z")
TOL = 3


def _events_one(truth: pd.DataFrame, pred: pd.DataFrame, **tags) -> list[dict]:
    m = truth[["track_id", "frame", "bonds"]].merge(
        pred.rename(columns={"bonds": "k_pred"}), on=["track_id", "frame"], how="left")
    if m.k_pred.isna().any():
        raise ValueError(f"{tags}: prediction does not cover every position")
    m = m.sort_values(["track_id", "frame"])
    return [{**tags, **r} for r in event_metrics(m.track_id.to_numpy(), m.frame.to_numpy(),
                                                 m.bonds.to_numpy(), m.k_pred.to_numpy(), TOL)]


def _pooled(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Pool counts over movies, then recompute the rates; timing errors weighted by matches."""
    def f(g):
        nt, npred, nm = g.n_true.sum(), g.n_pred.sum(), g.n_match.sum()
        p, r = nm / npred, nm / nt
        w = g.n_match / max(nm, 1)
        return pd.Series({"movies": len(g), "n_true": nt, "n_pred": npred, "n_match": nm,
                          "precision": p, "recall": r, "f1": 2 * p * r / (p + r),
                          "timing_mae_frames": (g.timing_mae_frames * w).sum(),
                          "timing_bias_frames": (g.timing_bias_frames * w).sum()})
    return df.groupby(keys).apply(f, include_groups=False).reset_index()


def cmd_events(version: str) -> None:
    rows = []
    for mid in BOND_EXAMPLES:
        tr = bondkin.load_tracks("examples_bonds", mid)
        pr = pd.read_csv(bondkin.REPO_ROOT / "results" / "examples" / version / "bonds" /
                         f"{mid}.csv")
        rows += _events_one(tr, pr, data="examples (real)", decoder=f"{version}, fitted",
                            movie=mid)
    for f in sorted((TWIN / "examples" / "tracks").glob("*.parquet")):
        tr = pd.read_parquet(f).sort_values(["track_id", "frame"])
        for kind, label in (("pred_fit", "fitted"), ("pred_true", "true parameters")):
            pr = pd.read_csv(TWIN / "examples" / kind / f"{f.stem}.csv")
            rows += _events_one(tr, pr, data="twins of the examples", decoder=label,
                                movie=f.stem)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "validation_events.csv", index=False, float_format="%.6g")
    pooled = _pooled(df, ["data", "decoder", "events"])
    pooled["events"] = pd.Categorical(pooled.events, ["all", "binding", "loss"])
    pooled = pooled.sort_values(["data", "decoder", "events"])
    per = df[df.data.str.startswith("examples")].pivot_table(
        index="movie", columns="events", values="f1").round(3)
    lines = [f"# Bond events (WP9; {now_utc()}, code {code_version()})", "",
             f"Events: unit changes of k between consecutive positions of a track, matched "
             f"one-to-one within ±{TOL} frames (same track and sign). Prediction: the "
             "per-position posterior mode (the submitted bonds), not a Viterbi path. Timing: "
             "predicted − true frame of matched events. Counts pooled over movies. In-sample: "
             "the examples' δ and τ_D were measured on them (WP2); the twins are not.", "",
             pooled.round(3).to_markdown(index=False), "",
             "F1 per bond example:", "", per.to_markdown(), ""]
    (TABLES / "validation_events.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_reliability(fit_version: str) -> None:
    edges = np.r_[0.0, np.arange(0.3, 1.0001, 0.1)]
    rows, all_p, all_hit = [], [], []
    for mid in BOND_EXAMPLES:
        tr = bondkin.load_tracks("examples_bonds", mid)[["track_id", "frame", "bonds"]]
        po = pd.read_parquet(bondkin.PROCESSED_DIR / "posteriors" / fit_version /
                             "examples_bonds" / f"{mid}.parquet")
        m = tr.merge(po, on=["track_id", "frame"], how="left")
        hit = (m.k_mode == m.bonds).to_numpy()
        p = m.p_mode.to_numpy()
        all_p.append(p)
        all_hit.append(hit)
        rows.append({"movie": mid, "positions": len(m), "share_exact": hit.mean(),
                     "mean_p_mode": p.mean()})
    p, hit = np.concatenate(all_p), np.concatenate(all_hit)
    b = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    rel = pd.DataFrame({"bin": b, "p": p, "hit": hit}).groupby("bin").agg(
        positions=("p", "size"), mean_p_mode=("p", "mean"), hit_rate=("hit", "mean"))
    rel.insert(0, "p_mode_bin", [f"[{edges[i]:.1f}, {edges[i + 1]:.1f})" for i in rel.index])
    rel["gap"] = rel.hit_rate - rel.mean_p_mode
    ece = float((rel.positions * rel.gap.abs()).sum() / rel.positions.sum())
    rel.to_csv(TABLES / "validation_reliability.csv", index=False, float_format="%.6g")
    lines = [f"# Bond posterior calibration (WP9; {now_utc()}, code {code_version()})", "",
             f"Bond examples, posteriors {fit_version} (= the submitted bonds). p_mode: posterior "
             "probability of the decoded k at a position; hit: decoded k = true k. Passes (07 § "
             "12) when |hit rate − mean p_mode| ≤ 0.03 in every bin. In-sample for δ and τ_D "
             "(WP2).", "", pd.DataFrame(rows).round(4).to_markdown(index=False), "",
             rel.round(4).to_markdown(index=False), "",
             f"Expected calibration error (position-weighted |gap|): {ece:.4f}; largest bin gap "
             f"{rel.gap.abs().max():.4f}.", ""]
    (TABLES / "validation_reliability.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


ABLATION = [("hmm_1k_noscale", "HMM, 1/k ladder (δ = 0), no particle scale", "zero", 0.01, False),
             ("hmm_ladder_noscale", "+ measured ladder (δ of the particle)", "particle", 0.01,
              False),
             ("hmm_ladder_scale", "+ particle mobility scale (τ_D = 0.133) = v1", "particle",
              None, False),
             ("hmm_delta_free", "+ δ free per movie (v2 … v5 bonds)", "particle", None, True)]


def _ablate_one(kind: str, mid: str, var: tuple, consts: dict, out) -> dict:
    name, _, dmode, tau, free = var
    with threadpool_limits(1):
        if kind == "examples":
            st = prepare_movie("examples_bonds", mid)
            part = str(bondkin.load_conditions()
                       .loc[st.condition_id, "particle"])
        else:
            tr = pd.read_parquet(TWIN / "examples" / "tracks" / f"{mid}T0.parquet")
            mv = bondkin.load_movies("examples_bonds").set_index("movie_id").loc[mid]
            st = steps_from_tracks(tr, dt_s=float(mv.dt_s), n_frames=int(mv.n_frames),
                                   set_name="twin", movie_id=f"{mid}T0", n_sites=6)
            part = str(bondkin.load_conditions()
                       .loc[mv.condition_id, "particle"])
        nu = estimate_nuisance(st)
        d = 0.0 if dmode == "zero" else float(consts["ladder"]["delta_by_particle"][part])
        tau_D = float(consts["scale"]["tau_D"]) if tau is None else tau
        init = initial_guess(st, st.n_sites, d, nu.sigma2_um2, nu.p_gap, nu.D_first_um2_s,
                             consts["baseline"]["half_window_frames"],
                             consts["first_step"]["ratio_to_D_anchor"])
        f = fit_movie(st, st.n_sites, d, nu.sigma2_um2, nu.p_gap, tau_D, init, free_delta=free)
        k_mode, _, _ = decode_movie(st, f)
    write_bonds_csv(out / name / kind / f"{st.movie_id}.csv", st.track_id, st.frame, k_mode)
    return {"variant": name, "data": kind, "movie": st.movie_id, "delta": f.delta,
            "tau_D": tau_D, "kon": f.kon_per_s, "kloss": f.kloss_per_s,
            "D_anchor": f.D_anchor_um2_s}


def _ablation_params(fits: pd.DataFrame) -> str:
    """Signed log10 errors of kon, kloss, D_anchor on the ablation twins (truth: WP4)."""
    tr = pd.read_csv(TABLES / "twin_examples_fits.csv").set_index("twin_id")
    f = fits[fits.data == "twins"].join(tr[["kon_true", "kloss_true", "D_true"]], on="movie")
    for par, t in (("kon", "kon_true"), ("kloss", "kloss_true"), ("D_anchor", "D_true")):
        f[f"err_{par}"] = np.log10(f[par] / f[t])
    g = f.groupby("variant", sort=False).agg(
        **{f"{p} mean abs error": (f"err_{p}", lambda x: x.abs().mean())
           for p in ("kon", "kloss", "D_anchor")},
        **{f"{p} mean signed error": (f"err_{p}", "mean") for p in ("kon", "kloss", "D_anchor")})
    names = {v[0]: v[1] for v in ABLATION}
    g.index = [names[i] for i in g.index]
    return g.round(4).to_markdown()


def cmd_ablation(jobs: int, refit: bool = True) -> None:
    if not refit:
        bonds = pd.read_csv(TABLES / "validation_ablation.csv")
        fits = pd.read_csv(TABLES / "validation_ablation_fits.csv")
        _ablation_md(bonds, fits)
        return
    consts = load_constants()
    out = bondkin.REPO_ROOT / "data" / "interim" / "ablation"
    if out.exists():
        shutil.rmtree(out)
    for v in ABLATION:
        for kind in ("examples", "twins"):
            (out / v[0] / kind).mkdir(parents=True)
    tw = out / "twin_tracks"
    tw.mkdir()
    for mid in BOND_EXAMPLES:
        shutil.copy(TWIN / "examples" / "tracks" / f"{mid}T0.parquet", tw)
    res = Parallel(n_jobs=jobs, verbose=5)(
        delayed(_ablate_one)(kind, mid, v, consts, out)
        for v in ABLATION for kind in ("examples", "twins") for mid in BOND_EXAMPLES)
    fits = pd.DataFrame(res)
    raw = bondkin.DATA_ROOT
    rows, texts = [], []
    for name, label, *_ in ABLATION:
        r = {"step": label}
        for kind, tracks in (("examples", raw / "examples_bonds" / "tracks"), ("twins", tw)):
            text, cmd = run_score_py("bonds", tracks, out / name / kind)
            texts.append(f"$ {cmd}\n{text}")
            per, overall = parse_bonds_output(text)
            r[f"{kind}: share exact (all)"] = float(
                (per.share_exact * per.positions).sum() / per.positions.sum())
            r[f"{kind}: per movie"] = ", ".join(f"{a} {b:.3f}" for a, b in
                                                zip(per.movie_id, per.share_exact))
        rows.append(r)
    (TABLES / "validation_ablation_score.txt").write_text("\n".join(texts))
    fits.to_csv(TABLES / "validation_ablation_fits.csv", index=False, float_format="%.6g")
    bonds = pd.DataFrame(rows)
    bonds.to_csv(TABLES / "validation_ablation.csv", index=False, float_format="%.6g")
    _ablation_md(bonds, fits)


def _ablation_md(bonds: pd.DataFrame, fits: pd.DataFrame) -> None:
    lines = [f"# Ablation (WP9; {now_utc()}, code {code_version()})", "",
             "Bond share exact by the organisers' score.py; examples: the three bond examples "
             "(in-sample for δ and τ_D, WP2); twins: WP4 twin T0 of each (true k known, not "
             "used for any constant). v0 (baseline WP1, windowed D on the ladder) scored 0.424 "
             "on the examples (score log). Raw scorer output: "
             "results/tables/validation_ablation_score.txt.", "",
             bonds.round(4).to_markdown(index=False), "",
             "The same fits on the three twins: errors of the rate and mobility parameters "
             "against the twins' truth (log10; one twin per bond example, so indicative):", "",
             _ablation_params(fits), "",
             "Kinetics on the three kinetics examples (mean |log10 error|, score log): v0 "
             "flux balance → v1 HMM rates → v2 δ free → v3 depletion clock c(t) → v5 class "
             "hierarchy and decisions:", "", _kinetics_from_log(), ""]
    (TABLES / "validation_ablation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _kinetics_from_log() -> str:
    """The last score-log row of each version v0, v1, v2, v3, v5 (kinetics columns)."""
    log = (TABLES / "scores_log.md").read_text().splitlines()
    rows = [r for r in log if r.startswith("| 20")]
    keep = {}
    for r in rows:
        c = [x.strip() for x in r.strip("|").split("|")]
        if c[2] in ("v0", "v1", "v2", "v3", "v5") and "SUPERSEDED" not in c[3]:
            keep[c[2]] = {"version": c[2], "date (UTC)": c[0], "code": c[1],
                          "bonds": c[5], "kon": c[7], "koff": c[8], "kdig": c[9],
                          "D_anchor": c[10]}
    return pd.DataFrame(list(keep.values())).to_markdown(index=False)


def cmd_coverage() -> None:
    """Coverage of the production 90 % intervals on the atlas twins (independent of the twin
    spread that widens them), plus the class-prior kdig coverage of WP7 (hierarchy_v5.md)."""
    import re

    from run_hierarchy import Z90, answer, l_posterior, movie_curves, twin_bias, widen

    L, wL = l_posterior()
    bias = twin_bias()
    rows = pd.read_csv(TABLES / "atlas_rows.csv")
    prof = pd.read_csv(TABLES / "atlas_profiles.csv")
    out = []
    for t in rows.itertuples():
        pr = prof[prof.twin_id == t.twin_id].sort_values("c_end")
        j = int(np.argmax(pr.ll_bind.to_numpy()))
        kl = float(pr.kloss_per_s.iloc[j])
        A = float(pr.A_total_bond_s.iloc[0])
        Lt = L * float(t.L0) / float(L[np.argmax(wL)])
        logM, lf, c = movie_curves(pr, kl, A, [1.0], Lt, wL)[1.0]
        post = np.exp(logM - logM.max())
        post /= post.sum()
        a = answer(post, lf, c, pr, kl)
        kon_c, kl_c = a["kon_l10"], a["kloss_l10"]
        hw_kon = np.hypot((kon_c[2] - kon_c[0]) / 2, Z90 * bias["kon_sd"])
        hw_kl = np.hypot((kl_c[2] - kl_c[0]) / 2, Z90 * bias["kloss_sd"])
        kloss_t = t.koff_true + t.kdig_true
        kd = a["f_star"] * 10 ** kl_c[1]
        kd_lo, kd_hi = widen(a["kdig_lo"], a["kdig_hi"], kd, Z90 * bias["kloss_sd"])
        ko = (1 - a["f_star"]) * 10 ** kl_c[1]
        ko_lo, ko_hi = widen(a["koff_lo"], a["koff_hi"], ko, Z90 * bias["kloss_sd"])
        out.append({"twin_id": t.twin_id, "cell": t.cell,
                    "kon": abs(np.log10(t.kon_true) - kon_c[1]) <= hw_kon,
                    "kloss": abs(np.log10(kloss_t) - kl_c[1]) <= hw_kl,
                    "kdig": kd_lo - 1e-12 <= t.kdig_true <= kd_hi + 1e-12,
                    "koff": ko_lo - 1e-12 <= t.koff_true <= ko_hi + 1e-12,
                    "D_anchor": abs(t.err_D) <= Z90 * bias["D_anchor_sd"]})
    cov = pd.DataFrame(out)
    cov.to_csv(TABLES / "validation_coverage_atlas.csv", index=False)
    summ = []
    for par, note in (("kon", "production interval (posterior over (L_ref, f), widened by the "
                       "depletion-twin spread)"), ("kloss", "as kon"),
                      ("koff", "movie alone (flat prior on f), production widening"),
                      ("kdig", "movie alone (flat prior on f), production widening"),
                      ("D_anchor", "twin-spread part only (fit standard error not stored): a "
                       "lower bound")):
        summ.append({"parameter": par, "data": "atlas twins", "n": len(cov),
                     "covered": int(cov[par].sum()), "coverage": float(cov[par].mean()),
                     "note": note})
    txt = (TABLES / "hierarchy_v5.md").read_text()
    m = re.search(r"kdig inside its 90 % interval in (\d+) of (\d+) twins", txt)
    if m:
        k, n = int(m.group(1)), int(m.group(2))
        summ.append({"parameter": "kdig", "data": "depletion twins", "n": n, "covered": k,
                     "coverage": k / n, "note": "production: class prior (WP7 twin check, "
                     "hierarchy_v5.md), 15 class-consistent + 9 counterfactual"})
    sm = pd.DataFrame(summ)
    sm.to_csv(TABLES / "validation_coverage.csv", index=False, float_format="%.4g")
    lines = [f"# Interval coverage on twins (WP9; {now_utc()}, code {code_version()})", "",
             "Target 85–95 % for 90 % intervals (07 § 12). Atlas twins (results/tables/"
             "atlas_rows.csv) were not used to set the twin spread that widens the intervals. "
             "No per-class bias correction is applied to them (they are not a class).", "",
             sm.round(3).to_markdown(index=False), "",
             "Per atlas cell (covered of n):", "",
             cov.groupby("cell")[["kon", "kloss", "koff", "kdig", "D_anchor"]].sum()
             .astype(int).to_markdown(), ""]
    (TABLES / "validation_coverage.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("events")
    e.add_argument("--version", default="v5")
    r = sub.add_parser("reliability")
    r.add_argument("--fit-version", default="v4")
    a = sub.add_parser("ablation")
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--tables-only", action="store_true",
                   help="rebuild the md from the saved csv and scorer output (no fitting)")
    sub.add_parser("coverage")
    args = ap.parse_args(argv)
    if args.cmd == "events":
        cmd_events(args.version)
    elif args.cmd == "reliability":
        cmd_reliability(args.fit_version)
    elif args.cmd == "ablation":
        cmd_ablation(args.jobs, refit=not args.tables_only)
    elif args.cmd == "coverage":
        cmd_coverage()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
