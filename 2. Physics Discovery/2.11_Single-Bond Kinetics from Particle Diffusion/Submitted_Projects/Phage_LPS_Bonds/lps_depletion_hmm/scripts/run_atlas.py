"""Identifiability atlas (WP9, 07 § 12): how well one movie identifies kdig, and how many bonds
are decoded right, as the experiment changes.

Design: one factor at a time around a reference movie (the C09 kinetics example SAUJ7P, its
true kon, koff, kdig, D_anchor; N = 6, δ of 9NA; σ², p_gap and landing rate measured on it; WP2
rate and mobility spreads; L0 = L_ref·rel_lps with L_ref the maximum of the WP5 posterior):

- particle concentration ×{1/6, 1, 6}: the landing rate;
- LPS concentration ×{1/6, 1, 6}: L0 and kon (kon ∝ LPS, as measured: C08/C09 6.4, C15/C09 1/5.5);
- frame interval dt ∈ {0.2, 1, 5} s at a fixed movie length of 1 h;
- movie length ∈ {0.5, 1, 2} h at dt = 1 s.

The full factorial (81 cells) does not fit in the time left; interactions between factors are
therefore not measured. Each twin is simulated (seed 20261218 + i), fitted (free δ), decoded,
and profiled with the production clock (3 + 3 rate-spread nodes, drift, clock thinned to 1 s
when dt < 1 s). Bonds are scored with the organisers' score.py. kdig is answered from the
movie alone: a flat prior on f = kdig/kloss over the WP7 grid, the WP5 L_ref posterior moved
to the twin's true L0 (same relative width), the expected-loss decision of bondkin.decide; no
class pooling (WP7 pooling narrows f further where a class has several movies).

Writes results/tables/atlas_{rows,profiles}.csv, atlas_summary.md, atlas_score.txt; twins
under data/interim/twin/atlas/.
"""

from __future__ import annotations

import argparse
import shutil
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import bondkin
from bondkin.constants import load_constants
from bondkin.decide import log_err, weighted_quantile
from bondkin.depletion import STOP_DROP, profile_movie
from bondkin.fit import decode_movie, fit_movie, initial_guess
from bondkin.hierarchy import F_GRID
from bondkin.nuisance import estimate_nuisance
from bondkin.prep import prepare_movie, steps_from_tracks, thin_steps
from bondkin.provenance import code_version, now_utc
from bondkin.scoring import parse_bonds_output, run_score_py
from bondkin.simulate import TwinParams, simulate_movie
from bondkin.submission import write_bonds_csv
from run_depletion_twin import KEEP_SHARE
from run_hierarchy import answer, l_posterior, movie_curves

SEED0 = 20261218
TABLES = bondkin.REPO_ROOT / "results" / "tables"
REF = "SAUJ7P"
# (cell, factor, level, rel_particle, rel_lps, dt_s, length_h)
CELLS = [("ref", "reference", 1.0, 1.0, 1.0, 1.0, 1.0),
         ("part_1/6", "particle concentration", 1 / 6, 1 / 6, 1.0, 1.0, 1.0),
         ("part_6", "particle concentration", 6.0, 6.0, 1.0, 1.0, 1.0),
         ("lps_1/6", "LPS concentration", 1 / 6, 1.0, 1 / 6, 1.0, 1.0),
         ("lps_6", "LPS concentration", 6.0, 1.0, 6.0, 1.0, 1.0),
         ("dt_0.2", "frame interval (s)", 0.2, 1.0, 1.0, 0.2, 1.0),
         ("dt_5", "frame interval (s)", 5.0, 1.0, 1.0, 5.0, 1.0),
         ("len_0.5", "movie length (h)", 0.5, 1.0, 1.0, 1.0, 0.5),
         ("len_2", "movie length (h)", 2.0, 1.0, 1.0, 1.0, 2.0)]


def reference(consts: dict, L_hat: float) -> TwinParams:
    """Twin parameters of the reference movie (module doc)."""
    truth = bondkin.load_kinetics_truth().set_index("movie_id").loc[REF]
    r = bondkin.load_movies("examples_kinetics").set_index("movie_id").loc[REF]
    st = prepare_movie("examples_kinetics", REF)
    nu = estimate_nuisance(st)
    T = (st.n_frames - 1) * st.dt_s
    lam = st.n_tracks / (r.label_fraction * T * KEEP_SHARE * 0.95)
    return TwinParams(
        n_sites=int(st.n_sites), dt_s=st.dt_s, n_frames=st.n_frames,
        kon_per_s=float(truth.kon), koff_per_s=float(truth.koff), kdig_per_s=float(truth.kdig),
        D_anchor_um2_s=float(truth.D_anchor),
        delta=float(consts["ladder"]["delta_by_particle"]["9NA"]), landing_rate_per_s=lam,
        L0=L_hat, tau_D=consts["scale"]["tau_D"], tau_on=consts["rate_spread"]["tau_on"],
        tau_loss=consts["rate_spread"]["tau_loss"], sigma2_um2=nu.sigma2_um2, p_gap=nu.p_gap,
        label_fraction=float(r.label_fraction))


def cell_params(ref: TwinParams, rel_part: float, rel_lps: float, dt: float,
                length_h: float) -> TwinParams:
    return replace(ref, dt_s=dt, n_frames=int(round(length_h * 3600 / dt)),
                   landing_rate_per_s=ref.landing_rate_per_s * rel_part,
                   kon_per_s=ref.kon_per_s * rel_lps, L0=ref.L0 * rel_lps)


def run_one(cell: tuple, p: TwinParams, i: int, consts: dict, out_dir) -> dict:
    """Simulate, fit, decode and profile one twin of one cell."""
    name = cell[0]
    twin_id = f"atlas_{name.replace('/', '-')}_T{i}"
    seed = SEED0 + i
    t0 = time.perf_counter()
    with threadpool_limits(1):
        tw = simulate_movie(p, seed=seed, movie_id=twin_id)
        tw.tracks.to_parquet(out_dir / "tracks" / f"{twin_id}.parquet", index=False)
        st = steps_from_tracks(tw.tracks, dt_s=p.dt_s, n_frames=p.n_frames, set_name="twin",
                               movie_id=twin_id, n_sites=p.n_sites,
                               label_fraction=p.label_fraction)
        nu = estimate_nuisance(st)
        d0 = consts["ladder"]["delta"]
        init = initial_guess(st, p.n_sites, d0, nu.sigma2_um2, nu.p_gap, nu.D_first_um2_s,
                             consts["baseline"]["half_window_frames"],
                             consts["first_step"]["ratio_to_D_anchor"])
        f = fit_movie(st, p.n_sites, d0, nu.sigma2_um2, nu.p_gap, consts["scale"]["tau_D"],
                      init, free_delta=True)
        k_mode, _, k_mean = decode_movie(st, f)
        write_bonds_csv(out_dir / "pred" / f"{twin_id}.csv", st.track_id, st.frame, k_mode)
        factor = max(1, int(round(1.0 / p.dt_s)))
        pr, load = profile_movie(st, f, f.x_hat, f.x_sd, k_mean, steps_fit=thin_steps(st, factor),
                                 u_nodes=3, v_nodes=3, nodes=1, drift=True,
                                 tau_on=consts["rate_spread"]["tau_on"],
                                 tau_loss=consts["rate_spread"]["tau_loss"], stop_drop=STOP_DROP)
    pr.insert(0, "twin_id", twin_id)
    row = {"cell": name, "factor": cell[1], "level": cell[2], "twin_id": twin_id, "seed": seed,
           "rel_particle": cell[3], "rel_lps": cell[4], "dt_s": p.dt_s, "n_frames": p.n_frames,
           "length_h": cell[6], "n_tracks": st.n_tracks, "n_positions": st.n_positions,
           "kon_true": p.kon_per_s, "koff_true": p.koff_per_s, "kdig_true": p.kdig_per_s,
           "D_true": p.D_anchor_um2_s, "L0": p.L0, "c_end_true": float(tw.c_frames[-1]),
           "share_fit": float(np.mean(k_mode == st.bonds)),
           "err_D": float(np.log10(f.D_anchor_um2_s / p.D_anchor_um2_s)),
           "seconds": time.perf_counter() - t0}
    return {"row": row, "profile": pr}


def kdig_alone(pr: pd.DataFrame, t: pd.Series, L: np.ndarray, wL: np.ndarray) -> dict:
    """kdig answered from the movie alone (flat prior on f; module doc)."""
    pr = pr.sort_values("c_end")
    j = int(np.argmax(pr.ll_bind.to_numpy()))
    kl = float(pr.kloss_per_s.iloc[j])
    A = float(pr.A_total_bond_s.iloc[0])
    Lt = L * float(t.L0) / float(L[np.argmax(wL)])
    logM, lf, c = movie_curves(pr, kl, A, [1.0], Lt, wL)[1.0]
    post = np.exp(logM - logM.max())
    post /= post.sum()
    a = answer(post, lf, c, pr, kl)
    f5, f95 = weighted_quantile(F_GRID, post, [0.05, 0.95])
    kloss_t = float(t.koff_true + t.kdig_true)
    return {"c_hat": float(pr.c_end.iloc[j]), "f_true": float(t.kdig_true) / kloss_t,
            "f_star": a["f_star"], "f_lo90": f5, "f_hi90": f95, "f_width90": f95 - f5,
            "err_kdig": float(log_err(a["f_star"] * kl, float(t.kdig_true))),
            "err_koff": float(log_err((1 - a["f_star"]) * kl, float(t.koff_true))),
            "err_kon": float(a["kon_l10"][1] - np.log10(t.kon_true)),
            "err_kloss": float(a["kloss_l10"][1] - np.log10(kloss_t)),
            "kdig_in_90": bool(a["kdig_lo"] - 1e-12 <= t.kdig_true <= a["kdig_hi"] + 1e-12)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--cells", nargs="*", default=None, help="subset of cell names")
    args = ap.parse_args(argv)
    consts = load_constants()
    L, wL = l_posterior()
    ref = reference(consts, float(L[np.argmax(wL)]))
    cells = [c for c in CELLS if args.cells is None or c[0] in args.cells]
    out_dir = bondkin.REPO_ROOT / "data" / "interim" / "twin" / "atlas"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("tracks", "pred"):
        (out_dir / sub).mkdir(parents=True)
    jobs = [(c, cell_params(ref, *c[3:]), i) for c in cells for i in range(args.seeds)]
    # heaviest first (positions × bond load), for load balance
    jobs.sort(key=lambda j: -j[1].n_frames * j[1].landing_rate_per_s * min(j[1].dt_s, 1.0)
              * np.sqrt(j[0][4]))
    print(f"{now_utc()} atlas: {len(cells)} cells x {args.seeds} seeds, {args.jobs} workers, "
          f"reference {REF}, L0 {ref.L0:.3g}, code {code_version()}", flush=True)
    t0 = time.perf_counter()
    res = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_one)(c, p, i, consts, out_dir) for c, p, i in jobs)
    rows = pd.DataFrame([r["row"] for r in res])
    prof = pd.concat([r["profile"] for r in res])
    prof.to_csv(TABLES / "atlas_profiles.csv", index=False, float_format="%.6g")
    text, cmd = run_score_py("bonds", out_dir / "tracks", out_dir / "pred")
    (TABLES / "atlas_score.txt").write_text(f"$ {cmd}\n{text}")
    per, _ = parse_bonds_output(text)
    rows["score"] = rows.twin_id.map(per.set_index("movie_id")["share_exact"])
    rows = rows.join(pd.DataFrame([kdig_alone(prof[prof.twin_id == t.twin_id], t, L, wL)
                                   for t in rows.itertuples()], index=rows.index))
    rows = rows.sort_values(["factor", "level", "seed"])
    rows.to_csv(TABLES / "atlas_rows.csv", index=False, float_format="%.6g")
    g = rows.groupby(["cell", "factor", "level"]).agg(
        n=("twin_id", "size"), tracks=("n_tracks", "mean"), positions=("n_positions", "mean"),
        score=("score", "mean"), c_end_true=("c_end_true", "mean"), c_hat=("c_hat", "mean"),
        f_true=("f_true", "mean"), f_star=("f_star", "mean"), f_width90=("f_width90", "mean"),
        err_kdig=("err_kdig", "mean"), err_koff=("err_koff", "mean"),
        err_kon=("err_kon", "mean"), err_kloss=("err_kloss", "mean"), err_D=("err_D", "mean"),
        kdig_in_90=("kdig_in_90", "sum"), hours=("seconds", lambda x: x.mean() / 3600))
    g = g.reset_index().sort_values(["factor", "level"])
    lines = [f"# Identifiability atlas (WP9; {now_utc()}, code {code_version()})", "",
             f"One factor at a time around {REF} (C09 kinetics example, true parameters); seeds "
             f"{SEED0} + i. score: share exact by the organisers' score.py (`{cmd}`). kdig "
             "from the movie alone (flat prior on f, L_ref posterior moved to the true L0); "
             "errors in log10 (scorer's formula for kdig and koff; signed for kon, kloss, "
             "D_anchor). f_width90: width of the 90 % interval of f = kdig/kloss.", "",
             g.round(4).to_markdown(index=False), ""]
    (TABLES / "atlas_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
