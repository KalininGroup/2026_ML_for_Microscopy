"""WP4: twins of the example movies — predictive check, recovery, free δ, Bayes ceiling.

    scripts/py scripts/run_twin.py --suite examples --seeds 5 --jobs 20

For each of the six example movies, ``--seeds`` twins (seeds 20261215 + i) are simulated with
bondkin.simulate at:
- examples_kinetics: the true kon, koff, kdig, D_anchor; δ of the particle type (WP2);
- examples_bonds: the v1 fit (kon, kloss; koff = kdig = kloss/2, irrelevant without depletion)
  and the movie's own δ from WP2 (fitted with its true k);
and, for both, the movie's σ², p_gap (bondkin.nuisance), label_fraction, length, dt, N, the WP2
spreads (τ_D, τ_on, τ_loss shared), no depletion (L0 = ∞), and a landing rate set so that the
expected number of tracks matches the real movie. Each twin is then:
1. summarised like the real movie (bondkin.simulate.summary_stats) — the predictive check;
2. fitted with the WP3 pipeline (δ of the type, as for real movies) — recovery;
3. fitted with δ free — identifiability of δ;
4. decoded with the fitted and with the true movie parameters (scales re-estimated at the
   truth) — the Bayes ceiling; both scored with the organisers' score.py.
Writes data/interim/twin/<suite>/ (tracks, predictions) and results/tables/twin_<suite>_*.csv.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import bondkin
from bondkin.constants import load_constants
from bondkin.fit import decode_movie, fit_at, fit_movie, initial_guess
from bondkin.nuisance import estimate_nuisance
from bondkin.prep import prepare_movie, steps_from_tracks
from bondkin.provenance import code_version, now_utc
from bondkin.scoring import parse_bonds_output, run_score_py
from bondkin.simulate import TwinParams, simulate_movie, summary_stats
from bondkin.submission import write_bonds_csv

SEED0 = 20261215
WP2_DELTA_BY_MOVIE = {"8PXAOX": 0.2593, "BWPU3Z": 0.2675, "9HV39E": 0.1844}  # emission_models.md 1b
KEEP_SHARE = 0.97  # assumed share of labelled landings that leave a track of >= 5 positions


def example_settings(consts: dict) -> list[dict]:
    cond = bondkin.load_conditions()
    truth = bondkin.load_kinetics_truth().set_index("movie_id")
    out = []
    for set_name in ("examples_bonds", "examples_kinetics"):
        for _, r in bondkin.load_movies(set_name).iterrows():
            st = prepare_movie(set_name, r.movie_id)
            nu = estimate_nuisance(st)
            particle = cond.loc[r.condition_id, "particle"]
            if set_name == "examples_kinetics":
                t = truth.loc[r.movie_id]
                kon, koff, kdig, D = t.kon, t.koff, t.kdig, t.D_anchor
                delta = consts["ladder"]["delta_by_particle"][particle]
                source = "truth"
            else:
                f = json.loads((bondkin.PROCESSED_DIR / "fits" / "v1" / set_name /
                                f"{r.movie_id}.json").read_text())
                kon, D = f["kon_per_s"], f["D_anchor_um2_s"]
                koff = kdig = 0.5 * f["kloss_per_s"]
                delta = WP2_DELTA_BY_MOVIE[r.movie_id]
                source = "v1 fit"
            T = (st.n_frames - 1) * st.dt_s
            lam = st.n_tracks / (r.label_fraction * T * KEEP_SHARE)
            out.append({"set": set_name, "movie_id": r.movie_id, "condition_id": r.condition_id,
                        "particle": particle, "source": source,
                        "type_delta": consts["ladder"]["delta_by_particle"][particle],
                        "params": TwinParams(
                            n_sites=int(st.n_sites), dt_s=st.dt_s, n_frames=st.n_frames,
                            kon_per_s=float(kon), koff_per_s=float(koff), kdig_per_s=float(kdig),
                            D_anchor_um2_s=float(D), delta=float(delta), landing_rate_per_s=lam,
                            tau_D=consts["scale"]["tau_D"], tau_on=consts["rate_spread"]["tau_on"],
                            tau_loss=consts["rate_spread"]["tau_loss"],
                            sigma2_um2=nu.sigma2_um2, p_gap=nu.p_gap,
                            label_fraction=float(r.label_fraction))})
    return out


def run_twin(cfg: dict, i: int, consts: dict, out_dir) -> dict:
    p: TwinParams = cfg["params"]
    twin_id = f"{cfg['movie_id']}T{i}"
    seed = SEED0 + i
    with threadpool_limits(1):
        t0 = time.perf_counter()
        tw = simulate_movie(p, seed=seed, movie_id=twin_id)
        t_sim = time.perf_counter() - t0
        tw.tracks.to_parquet(out_dir / "tracks" / f"{twin_id}.parquet", index=False)
        st = steps_from_tracks(tw.tracks, dt_s=p.dt_s, n_frames=p.n_frames, set_name="twin",
                               movie_id=twin_id, n_sites=p.n_sites)
        nu = estimate_nuisance(st)
        tauD = consts["scale"]["tau_D"]
        d_type = cfg["type_delta"]
        init = initial_guess(st, p.n_sites, d_type, nu.sigma2_um2, nu.p_gap, nu.D_first_um2_s,
                             consts["baseline"]["half_window_frames"],
                             consts["first_step"]["ratio_to_D_anchor"])
        f = fit_movie(st, p.n_sites, d_type, nu.sigma2_um2, nu.p_gap, tauD, init)
        k_fit, pm, _ = decode_movie(st, f)
        ff = fit_movie(st, p.n_sites, d_type, nu.sigma2_um2, nu.p_gap, tauD, init,
                       free_delta=True)
        kloss = p.koff_per_s + p.kdig_per_s
        ft = fit_at(st, p.n_sites, p.delta, p.sigma2_um2, p.p_gap, tauD, p.kon_per_s, kloss,
                    p.D_anchor_um2_s)
        k_true, _, _ = decode_movie(st, ft)
    write_bonds_csv(out_dir / "pred_fit" / f"{twin_id}.csv", st.track_id, st.frame, k_fit)
    write_bonds_csv(out_dir / "pred_true" / f"{twin_id}.csv", st.track_id, st.frame, k_true)
    row = {"twin_id": twin_id, "movie_id": cfg["movie_id"], "set": cfg["set"], "seed": seed,
           "source": cfg["source"], "kon_true": p.kon_per_s, "kloss_true": kloss,
           "D_true": p.D_anchor_um2_s, "delta_true": p.delta, "delta_type": d_type,
           "kon_fit": f.kon_per_s, "kloss_fit": f.kloss_per_s, "D_fit": f.D_anchor_um2_s,
           "se_log_kon": f.se_log_kon, "se_log_kloss": f.se_log_kloss,
           "se_log_D": f.se_log_D_anchor, "converged": f.converged,
           "delta_free": ff.delta, "se_delta_free": ff.se_delta, "kon_free": ff.kon_per_s,
           "kloss_free": ff.kloss_per_s, "D_free": ff.D_anchor_um2_s,
           "share_fit": float(np.mean(k_fit == st.bonds)),
           "share_true": float(np.mean(k_true == st.bonds)),
           "sigma2_est": nu.sigma2_um2, "p_gap_est": nu.p_gap, "n_cleavages": tw.n_cleavages,
           "sim_seconds": t_sim, "seconds": time.perf_counter() - t0}
    stats = {"twin_id": twin_id, "movie_id": cfg["movie_id"],
             **summary_stats(tw.tracks, p.dt_s, p.n_frames, p.n_sites)}
    return {"row": row, "stats": stats, "params": {"twin_id": twin_id, "seed": seed,
                                                   **p.as_dict()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", default="examples", choices=["examples"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=20)
    args = ap.parse_args(argv)
    consts = load_constants()
    out_dir = bondkin.REPO_ROOT / "data" / "interim" / "twin" / args.suite
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("tracks", "pred_fit", "pred_true"):
        (out_dir / sub).mkdir(parents=True)
    cfgs = example_settings(consts)
    print(f"{now_utc()} twins {args.suite}: {len(cfgs)} movies x {args.seeds} seeds, "
          f"code {code_version()}", flush=True)
    t0 = time.perf_counter()
    res = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_twin)(c, i, consts, out_dir) for c in cfgs for i in range(args.seeds))
    tables = bondkin.REPO_ROOT / "results" / "tables"
    rows = pd.DataFrame([r["row"] for r in res])
    rows.to_csv(tables / f"twin_{args.suite}_fits.csv", index=False, float_format="%.6g")
    pd.DataFrame([r["params"] for r in res]).to_csv(tables / "twin_manifest.csv", index=False)
    # predictive check: real movie against its twins
    real = []
    for c in cfgs:
        p = c["params"]
        t = pd.read_parquet(bondkin.tracks_path(c["set"], c["movie_id"]))
        real.append({"twin_id": "real", "movie_id": c["movie_id"],
                     **summary_stats(t, p.dt_s, p.n_frames, p.n_sites)})
    stats = pd.concat([pd.DataFrame(real), pd.DataFrame([r["stats"] for r in res])])
    stats.to_csv(tables / f"twin_{args.suite}_ppc.csv", index=False, float_format="%.6g")
    # Bayes ceiling with the organisers' scorer
    for kind in ("pred_fit", "pred_true"):
        text, cmd = run_score_py("bonds", out_dir / "tracks", out_dir / kind)
        (tables / f"twin_{args.suite}_score_{kind}.txt").write_text(f"$ {cmd}\n{text}")
        per, overall = parse_bonds_output(text)
        print(f"score.py bonds {kind}: share exact {overall['all']['share_exact']:.4f}")
    print(f"done in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
