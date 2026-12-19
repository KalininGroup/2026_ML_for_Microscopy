"""WP5 step 4: does the binding clock find κ on twins with known LPS depletion?

    scripts/py scripts/run_depletion_twin.py --seeds 5 --jobs 20

Six settings × ``--seeds`` twins (seeds 20261216 + i), all N = 6, dt = 1 s, simulated with
bondkin.simulate (M1 with depletion: c(t) = 1 − cleavages/L0, landings ∝ c), L_ref = 2.5·10⁵
(order of magnitude from SAUJ7P, WP5 exploration; L0 = L_ref · rel_lps_conc):

- ``C09_ref``: SAUJ7P's true parameters (kdig 0.0112) — reference settings, weak depletion;
- ``C09_null``: the same with kdig = 0 (koff = kloss);
- ``C12_null``: FZKVZK's true parameters (kdig = 0; long-lived particles);
- ``C13_strong`` / ``C13_null``: the v2 fit of 8UY7RY (6× particles) with kdig = kloss/2 / 0;
- ``C08_strong``: the v2 fit of BA4UGK (6× LPS, L0 = 6 L_ref) with kdig = kloss/2;
- WP8, with ``--only``: ``C15_hard``, ``C05_hard``, ``C11_hard``, ``C03_hard`` and ``C01_hard``
  (N = 18), ``C10_hard`` (dt = 0.2 s, clock thinned to 1 s as in production): the v4 fit of the
  median-size data/ movie of the class with its WP7 share f = kdig/kloss.

Each twin goes through the real pipeline: nuisance, κ = 0 fit with δ free (v2), decoding,
bond load A(t) from the posterior mean k, binding profile over c_end (each track's binding
multiplier integrated with ``--u-nodes`` nodes; 1 = not integrated), landing profile.
Writes results/tables/depletion_twin_{rows,profiles}.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import bondkin
from bondkin.constants import load_constants
from bondkin.depletion import STOP_DROP, bond_load, profile_movie, read_profile
from bondkin.fit import decode_movie, fit_movie, initial_guess
from bondkin.nuisance import estimate_nuisance
from bondkin.prep import prepare_movie, steps_from_tracks, thin_steps
from bondkin.provenance import code_version, now_utc
from bondkin.simulate import TwinParams, simulate_movie

SEED0 = 20261216
L_REF = 2.5e5
KEEP_SHARE = 0.97


def settings(consts: dict) -> list[dict]:
    truth = bondkin.load_kinetics_truth().set_index("movie_id")
    v2 = pd.read_csv(bondkin.PROCESSED_DIR / "predictions" / "v2" / "params.csv"
                     ).set_index("movie_id")
    out = []

    def add(name, set_name, movie_id, kon, koff, kdig, D, delta, rel_lps, c_mean):
        r = bondkin.load_movies(set_name).set_index("movie_id").loc[movie_id]
        st = prepare_movie(set_name, movie_id)
        nu = estimate_nuisance(st)
        T = (st.n_frames - 1) * st.dt_s
        lam = st.n_tracks / (r.label_fraction * T * KEEP_SHARE * c_mean)
        out.append({"setting": name, "template": movie_id, "rel_lps_conc": rel_lps,
                    "params": TwinParams(
                        n_sites=int(st.n_sites), dt_s=st.dt_s, n_frames=st.n_frames,
                        kon_per_s=float(kon), koff_per_s=float(koff), kdig_per_s=float(kdig),
                        D_anchor_um2_s=float(D), delta=float(delta), landing_rate_per_s=lam,
                        L0=L_REF * rel_lps, tau_D=consts["scale"]["tau_D"],
                        tau_on=consts["rate_spread"]["tau_on"],
                        tau_loss=consts["rate_spread"]["tau_loss"], sigma2_um2=nu.sigma2_um2,
                        p_gap=nu.p_gap, label_fraction=float(r.label_fraction))})

    d9 = consts["ladder"]["delta_by_particle"]["9NA"]
    s = truth.loc["SAUJ7P"]
    add("C09_ref", "examples_kinetics", "SAUJ7P", s.kon, s.koff, s.kdig, s.D_anchor, d9, 1, 0.95)
    add("C09_null", "examples_kinetics", "SAUJ7P", s.kon, s.koff + s.kdig, 0.0, s.D_anchor, d9,
        1, 1.0)
    z = truth.loc["FZKVZK"]
    add("C12_null", "examples_kinetics", "FZKVZK", z.kon, z.koff, 0.0, z.D_anchor, d9, 1, 1.0)
    for name, mid, rel, share in (("C13_strong", "8UY7RY", 1, 0.5), ("C13_null", "8UY7RY", 1, 0),
                                  ("C08_strong", "BA4UGK", 6, 0.5)):
        f = v2.loc[mid]
        add(name, "data", mid, f.kon, (1 - share) * f.kloss, share * f.kloss, f.D_anchor,
            f.delta, rel, 0.85 if share > 0 else 1.0)
    # diagnostic variants (run only with --only): which part of the rate spread biases the clock
    base = next(c for c in out if c["setting"] == "C13_strong")
    for name, mod in (("C13_strong_nolossspread", {"tau_loss": 0.0}),
                      ("C13_strong_nospread", {"tau_on": 0.0, "tau_loss": 0.0})):
        out.append({**base, "setting": name, "params": replace(base["params"], **mod),
                    "diagnostic": True})
    # WP8 hard settings (run only with --only): the v4 fit of the median-size data/ movie of
    # the class, kdig/kloss = the class's WP7 answer for that movie, the class's rel_lps_conc
    v4 = pd.read_csv(bondkin.PROCESSED_DIR / "predictions" / "v4dec" / "params.csv"
                     ).set_index("movie_id")
    k5 = pd.read_csv(bondkin.REPO_ROOT / "results" / "tables" / "kinetics_v5.csv"
                     ).set_index("movie_id")
    for name, mid, rel in (("C15_hard", "6XUEVO", 1 / 6), ("C05_hard", "D9IXT9", 1),
                           ("C11_hard", "6HPY7T", 1), ("C03_hard", "ZHC6P8", 1),
                           ("C01_hard", "CZU2XZ", 1), ("C10_hard", "L7GDB1", 1)):
        f, share = v4.loc[mid], float(k5.loc[mid, "f_star"])
        n0 = len(out)
        add(name, "data", mid, f.kon, (1 - share) * f.kloss, share * f.kloss, f.D_anchor,
            f.delta, rel, 0.9 if share > 0 else 1.0)
        out[n0]["diagnostic"] = True
    # mobility drift of 8 %/h (as measured in 8PXAOX, 07 § 1 item 13), with and without LPS
    # depletion: does the clock need the drift term?
    for src, name in (("C09_ref", "C09_ref_drift"), ("C09_null", "C09_null_drift")):
        b = next(c for c in out if c["setting"] == src)
        out.append({**b, "setting": name, "params": replace(b["params"], drift_per_h=0.08),
                    "diagnostic": True})
    return out


def run_one(cfg: dict, i: int, consts: dict, u_nodes: int, v_nodes: int = 1,
            x_nodes: int = 3, drift: bool = False) -> dict:
    p: TwinParams = cfg["params"]
    twin_id = f"{cfg['setting']}T{i}"
    seed = SEED0 + i
    t0 = time.perf_counter()
    with threadpool_limits(1):
        tw = simulate_movie(p, seed=seed, movie_id=twin_id)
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
        _, _, k_mean = decode_movie(st, f)
        t_fit = time.perf_counter() - t0
        # as in production (run_profiles.py --thin-to-s 1): the binding clock of a dt < 1 s
        # movie runs on one position per second
        factor = max(1, int(round(1.0 / p.dt_s)))
        pr, load = profile_movie(st, f, f.x_hat, f.x_sd, k_mean, u_nodes=u_nodes,
                                 steps_fit=thin_steps(st, factor),
                                 tau_on=consts["rate_spread"]["tau_on"], v_nodes=v_nodes,
                                 tau_loss=consts["rate_spread"]["tau_loss"], nodes=x_nodes,
                                 stop_drop=STOP_DROP, drift=drift)
        load_true = bond_load(st, st.bonds.astype(float))
    rb = read_profile(pr.c_end, pr.ll_bind)
    rl = read_profile(pr.c_end, pr.ll_land)
    rs = read_profile(pr.c_end, pr.ll_bind + pr.ll_land)
    c_true = float(tw.c_frames[-1])
    j = int(np.argmax(pr.ll_bind.to_numpy()))
    # binding profile at the true c_end (linear interpolation on the grid)
    o = np.argsort(pr.c_end.to_numpy())
    ll_at_true = float(np.interp(c_true, pr.c_end.to_numpy()[o], pr.ll_bind.to_numpy()[o]))
    row = {"twin_id": twin_id, "setting": cfg["setting"], "template": cfg["template"],
           "seed": seed, "kon_true": p.kon_per_s, "koff_true": p.koff_per_s,
           "kdig_true": p.kdig_per_s, "L0": p.L0, "c_end_true": c_true,
           "n_cleavages": tw.n_cleavages, "n_tracks": st.n_tracks,
           "A_total_post": load.A_total, "A_total_truek": load_true.A_total,
           "kon_fit0": f.kon_per_s, "kloss_fit0": f.kloss_per_s, "delta_fit": f.delta,
           "c_hat_bind": rb["c_hat"], "c_lo_bind": rb["c_lo"], "c_hi_bind": rb["c_hi"],
           "drop1_bind": rb["drop_at_1"], "dl_true_bind": ll_at_true - rb["ll_max"],
           "c_hat_land": rl["c_hat"], "c_lo_land": rl["c_lo"], "c_hi_land": rl["c_hi"],
           "drop1_land": rl["drop_at_1"], "c_hat_sum": rs["c_hat"], "drop1_sum": rs["drop_at_1"],
           "kon_at_hat": float(pr.kon_per_s.iloc[j]), "kloss_at_hat": float(pr.kloss_per_s.iloc[j]),
           "drift_true": p.drift_per_h, "drift_beta_at_hat": float(pr.drift_beta.iloc[j]),
           "seconds_fit": t_fit, "seconds": time.perf_counter() - t0}
    pr.insert(0, "twin_id", twin_id)
    return {"row": row, "profile": pr}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--only", nargs="*", default=None, help="settings to run")
    ap.add_argument("--u-nodes", type=int, default=3, help="nodes for each track's binding "
                    "multiplier (1: none)")
    ap.add_argument("--v-nodes", type=int, default=1, help="nodes for each track's loss "
                    "multiplier (1: none)")
    ap.add_argument("--x-nodes", type=int, default=3, help="Gauss–Hermite nodes over each "
                    "track's mobility scale in the θ-step (1: plug-in x̂, re-estimated)")
    ap.add_argument("--drift", action="store_true", help="re-fit a mobility drift in the clock")
    ap.add_argument("--tag", default="", help="suffix of the output tables")
    args = ap.parse_args(argv)
    consts = load_constants()
    cfgs = [c for c in settings(consts) if (c["setting"] in args.only if args.only
                                              else not c.get("diagnostic"))]
    print(f"{now_utc()} depletion twins: {len(cfgs)} settings x {args.seeds} seeds, "
          f"u_nodes {args.u_nodes}, v_nodes {args.v_nodes}, x_nodes {args.x_nodes}, drift {args.drift}, code {code_version()}", flush=True)
    t0 = time.perf_counter()
    res = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_one)(c, i, consts, args.u_nodes, args.v_nodes, args.x_nodes,
                         args.drift) for c in cfgs for i in range(args.seeds))
    tables = bondkin.REPO_ROOT / "results" / "tables"
    rows = pd.DataFrame([r["row"] for r in res])
    rows.to_csv(tables / f"depletion_twin{args.tag}_rows.csv", index=False, float_format="%.6g")
    pd.concat([r["profile"] for r in res]).to_csv(tables / f"depletion_twin{args.tag}_profiles.csv",
                                                  index=False, float_format="%.12g")
    (tables / f"depletion_twin{args.tag}_settings.json").write_text(json.dumps(
        [{"setting": c["setting"], "template": c["template"], **c["params"].as_dict()}
         for c in cfgs], indent=1, default=float))
    pd.set_option("display.width", 220)
    cols = ["setting", "c_end_true", "c_hat_bind", "c_lo_bind", "c_hi_bind", "drop1_bind",
            "dl_true_bind", "c_hat_land", "drop1_land", "A_total_post", "A_total_truek"]
    print(rows[cols].round(3).to_string())
    print(f"done in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
