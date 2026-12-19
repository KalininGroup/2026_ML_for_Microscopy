"""WP8: twins of the hard settings — where the examples are silent.

    scripts/py scripts/run_hard_twins.py --seeds 3 --jobs 12

One template movie per hard class of data/ (the movie with the median number of tracks):
C11 (dt = 5 s), C10 (dt = 0.2 s), C01 and C03 (N = 18), C05 (high noise), C15 (6× particles,
1/6 LPS: short tracks), and C09 (reference, dt = 1 s, N = 6) as the control. Each twin
(bondkin.simulate, seeds 20261217 + i) uses the template's v4 fit (kon, kloss, D_anchor, δ
free), its σ² and p_gap (bondkin.nuisance), label_fraction, length, N, the WP2 spreads
(τ_D, τ_on, τ_loss), no depletion (L0 = ∞: the engine is tested here, depletion in WP5), and a
landing rate matching the template's track count. Each twin is then fitted with the pipeline of
the submission (``fit.fit_movie`` with δ free from the pooled value, σ² and p_gap from
``bondkin.nuisance``) and decoded with the fitted and with the true parameters (scales
re-estimated at the truth: the ceiling of this decoder). Recorded per twin: share exact (fit,
truth), log10 errors of kon, kloss, D_anchor, error of δ, σ² estimated vs true, the share of
steps with more than one bond change. Bonds are scored with the organisers' score.py per
setting. Writes data/interim/twin/hard/ and results/tables/twin_hard_*.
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
from bondkin.simulate import TwinParams, simulate_movie
from bondkin.submission import write_bonds_csv

SEED0 = 20261217
KEEP_SHARE = 0.97
SETTINGS = {"C11": "dt = 5 s", "C10": "dt = 0.2 s", "C01": "N = 18, 9NA",
            "C03": "N = 18, P22, 1/6 particles", "C05": "high noise",
            "C15": "6x particles, 1/6 LPS", "C09": "reference (control)"}
TABLES = bondkin.REPO_ROOT / "results" / "tables"


def templates(consts: dict, classes) -> list[dict]:
    mv = bondkin.load_movies("data")
    out = []
    for g in classes:
        sub = mv[mv.condition_id == g].sort_values("n_tracks")
        r = sub.iloc[len(sub) // 2]
        f = json.loads((bondkin.PROCESSED_DIR / "fits" / "v4" / "data" /
                        f"{r.movie_id}.json").read_text())
        st = prepare_movie("data", r.movie_id)
        nu = estimate_nuisance(st)
        T = (st.n_frames - 1) * st.dt_s
        lam = st.n_tracks / (r.label_fraction * T * KEEP_SHARE)
        kl = f["kloss_per_s"]
        out.append({"setting": g, "label": SETTINGS[g], "template": r.movie_id,
                    "params": TwinParams(
                        n_sites=int(st.n_sites), dt_s=st.dt_s, n_frames=st.n_frames,
                        kon_per_s=f["kon_per_s"], koff_per_s=0.5 * kl, kdig_per_s=0.5 * kl,
                        D_anchor_um2_s=f["D_anchor_um2_s"], delta=f["delta"],
                        landing_rate_per_s=lam, tau_D=consts["scale"]["tau_D"],
                        tau_on=consts["rate_spread"]["tau_on"],
                        tau_loss=consts["rate_spread"]["tau_loss"], sigma2_um2=nu.sigma2_um2,
                        p_gap=nu.p_gap, label_fraction=float(r.label_fraction))})
    return out


def run_one(cfg: dict, i: int, consts: dict, out_dir) -> dict:
    """Simulate, fit, decode one twin; i is the seed index (seed = SEED0 + i)."""
    p: TwinParams = cfg["params"]
    twin_id = f"{cfg['setting']}_{cfg['template']}T{i}"
    seed = SEED0 + i
    with threadpool_limits(1):
        t0 = time.perf_counter()
        tw = simulate_movie(p, seed=seed, movie_id=twin_id)
        tw.tracks.to_parquet(out_dir / "tracks" / f"{twin_id}.parquet", index=False)
        st = steps_from_tracks(tw.tracks, dt_s=p.dt_s, n_frames=p.n_frames, set_name="twin",
                               movie_id=twin_id, n_sites=p.n_sites)
        nu = estimate_nuisance(st)
        tauD = consts["scale"]["tau_D"]
        d0 = float(consts["ladder"]["delta"])
        init = initial_guess(st, p.n_sites, d0, nu.sigma2_um2, nu.p_gap, nu.D_first_um2_s,
                             consts["baseline"]["half_window_frames"],
                             consts["first_step"]["ratio_to_D_anchor"])
        f = fit_movie(st, p.n_sites, d0, nu.sigma2_um2, nu.p_gap, tauD, init, free_delta=True)
        k_fit, _, _ = decode_movie(st, f)
        kloss = p.koff_per_s + p.kdig_per_s
        ft = fit_at(st, p.n_sites, p.delta, p.sigma2_um2, p.p_gap, tauD, p.kon_per_s, kloss,
                    p.D_anchor_um2_s)
        k_true, _, _ = decode_movie(st, ft)
    write_bonds_csv(out_dir / "pred_fit" / f"{twin_id}.csv", st.track_id, st.frame, k_fit)
    write_bonds_csv(out_dir / "pred_true" / f"{twin_id}.csv", st.track_id, st.frame, k_true)
    b = st.bonds
    same = st.track_index[1:] == st.track_index[:-1]
    jump = np.abs(np.diff(b))[same]
    return {"setting": cfg["setting"], "label": cfg["label"], "template": cfg["template"],
            "twin_id": twin_id, "seed": seed, "n_sites": p.n_sites, "dt_s": p.dt_s,
            "n_positions": st.n_positions, "n_tracks": st.n_tracks,
            "share_fit": float(np.mean(k_fit == b)), "share_true": float(np.mean(k_true == b)),
            "err_kon": float(np.log10(f.kon_per_s / p.kon_per_s)),
            "err_kloss": float(np.log10(f.kloss_per_s / kloss)),
            "err_D": float(np.log10(f.D_anchor_um2_s / p.D_anchor_um2_s)),
            "delta_true": p.delta, "delta_fit": f.delta,
            "sigma2_true": p.sigma2_um2, "sigma2_est": nu.sigma2_um2,
            "share_steps_multi": float(np.mean(jump >= 2)) if jump.size else np.nan,
            "share_steps_change": float(np.mean(jump >= 1)) if jump.size else np.nan,
            "converged": f.converged, "seconds": time.perf_counter() - t0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--suite", default="hard")
    ap.add_argument("--seed-offset", type=int, default=0, help="first seed = 20261217 + offset")
    args = ap.parse_args(argv)
    consts = load_constants()
    out_dir = bondkin.REPO_ROOT / "data" / "interim" / "twin" / args.suite
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("tracks", "pred_fit", "pred_true"):
        (out_dir / sub).mkdir(parents=True)
    cfgs = templates(consts, args.settings)
    print(f"{now_utc()} hard twins: {len(cfgs)} settings x {args.seeds} seeds, "
          f"{args.jobs} workers, code {code_version()}", flush=True)
    jobs = sorted([(c, i) for c in cfgs
                   for i in range(args.seed_offset, args.seed_offset + args.seeds)],
                  key=lambda ci: -ci[0]["params"].n_frames * ci[0]["params"].n_sites)
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_one)(c, i, consts, out_dir) for c, i in jobs)
    df = pd.DataFrame(rows).sort_values(["setting", "seed"])
    df.to_csv(TABLES / f"twin_{args.suite}_rows.csv", index=False, float_format="%.6g")
    pd.DataFrame([{"setting": c["setting"], "template": c["template"], **c["params"].as_dict()}
                  for c in cfgs]).to_csv(TABLES / f"twin_{args.suite}_settings.csv", index=False)
    # organisers' scorer, per setting
    lines = [f"# WP8 hard-setting twins ({args.suite}; {now_utc()}, code {code_version()})", "",
             "Seeds 20261217 + i; templates: data/ movie with the median track count; v4 fit "
             "parameters; no depletion. Share exact by the organisers' score.py (fit: fitted "
             "parameters; truth: true parameters, the decoder's ceiling). Errors in log10.", ""]
    for kind in ("pred_fit", "pred_true"):
        text, cmd = run_score_py("bonds", out_dir / "tracks", out_dir / kind)
        (TABLES / f"twin_{args.suite}_score_{kind}.txt").write_text(f"$ {cmd}\n{text}")
        per, _ = parse_bonds_output(text)
        col = "score_fit" if kind == "pred_fit" else "score_true"
        df[col] = df.twin_id.map(per.set_index("movie_id")["share_exact"])
    g = df.groupby(["setting", "label"]).agg(
        n=("twin_id", "size"), score_fit=("score_fit", "mean"), score_true=("score_true", "mean"),
        gap=("share_fit", lambda x: np.nan), kon=("err_kon", "mean"), kon_sd=("err_kon", "std"),
        kloss=("err_kloss", "mean"), kloss_sd=("err_kloss", "std"), D=("err_D", "mean"),
        D_sd=("err_D", "std"), delta_err=("delta_fit", "mean"), sigma2_true=("sigma2_true", "mean"),
        sigma2_est=("sigma2_est", "mean"), multi=("share_steps_multi", "mean"),
        change=("share_steps_change", "mean"), sec=("seconds", "mean"))
    g["gap"] = g.score_true - g.score_fit
    g["delta_err"] = df.groupby(["setting", "label"]).apply(
        lambda x: (x.delta_fit - x.delta_true).mean(), include_groups=False)
    lines += [g.reset_index().round(4).to_markdown(index=False), ""]
    (TABLES / f"twin_{args.suite}_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
