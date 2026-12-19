"""Optics study, main analysis: landmark positions in three modalities and the registered confirmatory test.

    python scripts/optics_run.py                      # everything (about 3 minutes on one core)
    python scripts/optics_run.py --reuse-variants     # same numbers from the stored variant landmarks (seconds)
    python scripts/optics_run.py --skip-ensemble      # default configuration only (seconds)

Reads the Hu and Zhang files from $CASCADE_HUNTERS_DATA/experiment (or --hu / --zhang), the registered tunnelling
table results/real/features.json and the challenge theory library. Writes results/optics/summary.json,
landmarks.json, hu_variants.npz and TABLE.md. Protocol: results/optics/PREREG_OPTICS.md and AMENDMENT_1.md.
No twist angle is read, estimated or used anywhere in this study.
"""
import argparse
import itertools
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc  # noqa: E402

NS = oc.NEIGHBOURHOODS
ALL_N = NS + oc.ANCHORS
CONTROLS = ("C0 integer", "C1a constant (other device)", "C1b constant (target, leave-one-out)",
            "C2 integer-locked sawtooth")
SEED_ENSEMBLE, SEED_POWER = 20261901, 20261904
P_NULL = 0.01


def strict(lm):
    """Usable for the verdict: registered status rule and the noise-calibrated screen of Amendment 1."""
    return oc.usable(lm) and lm.get("p_null", 0.0) < P_NULL


def pos_array(lms, which, ns=ALL_N):
    return np.array([lms[n][which]["pos"] if oc.usable(lms[n][which]) else np.nan for n in ns], float)


def errors(dMH, dOH, dMZ):
    """Mean absolute errors of the five predictors for the target departures dMH (arrays over n = 1, 2, 3)."""
    loo = np.array([np.mean(np.delete(dMH, i)) for i in range(len(dMH))])
    return {"P transfer (Zhang)": float(np.mean(np.abs(dMH - dMZ))),
            CONTROLS[0]: float(np.mean(np.abs(dMH))),
            CONTROLS[1]: float(np.mean(np.abs(dMH - np.mean(dMZ)))),
            CONTROLS[2]: float(np.mean(np.abs(dMH - loo))),
            CONTROLS[3]: float(np.mean(np.abs(dOH)))}


def errors_batch(dMH, dOH, dMZ):
    """Vectorised version of errors(): inputs (n_draw, 3); returns dict of (n_draw,) arrays (NaN if any missing)."""
    loo = (dMH.sum(1, keepdims=True) - dMH) / 2.0
    return {"P transfer (Zhang)": np.abs(dMH - dMZ).mean(1), CONTROLS[0]: np.abs(dMH).mean(1),
            CONTROLS[1]: np.abs(dMH - dMZ.mean(1, keepdims=True)).mean(1),
            CONTROLS[2]: np.abs(dMH - loo).mean(1), CONTROLS[3]: np.abs(dOH).mean(1)}


def hu_variants(E, nu, R, log):
    """Landmark positions for every extraction variant of the protocol. Arrays (variant, hp, side, n)."""
    grid = oc.HU_GRID
    combos = list(itertools.product(grid["sigma_e"], grid["fine"], grid["gate_smooth"], grid["tracker"],
                                    grid["window"], grid["span"]))
    hps = list(itertools.product(oc.H_GRID, oc.P_GRID))
    M = np.full((len(combos), len(hps), 2, len(ALL_N)), np.nan)
    O = np.full_like(M, np.nan)
    untracked = np.zeros((len(combos), 2))
    stage, tracks = {}, {}
    t0 = time.time()
    for v, (sig, fine, gs, tr, win, span) in enumerate(combos):
        key = (sig, fine, gs, tr, win)
        if key not in tracks:
            tracks[key] = oc.hu_track(E, R, dict(sigma_e=sig, fine=fine, gate_smooth=gs, tracker=tr, window=win),
                                      stage)
        e_res = tracks[key]
        dE, _ = oc.hu_shift(nu, e_res, span)
        for s, side in enumerate((+1, -1)):
            untracked[v, s] = oc.untracked_fraction(nu, e_res, side)
            for k, (h, p) in enumerate(hps):
                lms, _ = oc.hu_landmarks(nu, dE, side, h, p)
                M[v, k, s] = pos_array(lms, "M")
                O[v, k, s] = pos_array(lms, "O")
        if v % 54 == 53:
            log(f"  Hu variants {v + 1}/{len(combos)}  {time.time() - t0:.0f} s")
    return dict(M=M, O=O, untracked=untracked, combos=combos, hps=hps)


def zhang_variants(z, ti):
    hps = list(itertools.product(oc.H_GRID, oc.P_GRID))
    M = np.full((len(hps), len(ALL_N)), np.nan); O = np.full_like(M, np.nan)
    for k, (h, p) in enumerate(hps):
        lms, _ = oc.curve_landmarks(z["nu"], z["mu"][ti], "derivative", h, p)
        M[k] = pos_array(lms, "M"); O[k] = pos_array(lms, "O")
    return dict(M=M, O=O, hps=hps)


def ensemble(hv, zv, prior, n_draw=20000, seed=SEED_ENSEMBLE):
    """Registered joint uncertainty ensemble: P(e_P < e_C) per control; a missing landmark is a loss for P."""
    rng = np.random.default_rng(seed)
    a_w, b_w = oc.PRIORS[prior]
    iN = [ALL_N.index(n) for n in NS]
    MH = hv["M"][:, :, 0][:, :, iN].reshape(-1, 3); OH = hv["O"][:, :, 0][:, :, iN].reshape(-1, 3)
    MZ = zv["M"][:, iN]
    ih = rng.integers(0, len(MH), n_draw); iz = rng.integers(0, len(MZ), n_draw)
    aH, aZ = rng.uniform(-a_w, a_w, (2, n_draw, 1)); bH, bZ = rng.uniform(-b_w, b_w, (2, n_draw, 1))
    n = np.array(NS, float)[None, :]
    dMH = (1 + bH) * MH[ih] + aH - n; dOH = (1 + bH) * OH[ih] + aH - n; dMZ = (1 + bZ) * MZ[iz] + aZ - n
    e = errors_batch(dMH, dOH, dMZ)
    ok = np.isfinite(e["P transfer (Zhang)"]) & np.isfinite(e[CONTROLS[3]])
    out = {"prior": prior, "n_draw": n_draw, "seed": seed, "fraction_complete": float(ok.mean()),
           "median_error": {k: float(np.nanmedian(v)) for k, v in e.items()},
           "error_q05_q95": {k: [float(np.nanquantile(v, 0.05)), float(np.nanquantile(v, 0.95))] for k, v in e.items()},
           "P_win": {c: float(np.mean(ok & (e["P transfer (Zhang)"] < e[c]))) for c in CONTROLS},
           "P_win_given_computable": {c: float(np.mean(e["P transfer (Zhang)"][ok] < e[c][ok])) for c in CONTROLS},
           "P_error_le_0.05": float(np.mean(ok & (e["P transfer (Zhang)"] <= 0.05)))}
    return out


def power(dMZ, dOZ, sdH_M, sdH_O, sdZ_M, prior, gross=(0.0, 0.0), n_draw=20000, seed=SEED_POWER):
    """How often rule (b)+(d) would pass in two simulated worlds with the measured uncertainties.

    coincident: true Hu departures equal Zhang's (maximum and onset). constant-only: true Hu departures equal
    the mean of Zhang's three. Observation = truth + Gaussian extraction scatter + a calibration draw per device.
    gross = (rate for M, rate for O): a Hu landmark is instead misassigned by +-U(0.1, 0.5) with that probability."""
    rng = np.random.default_rng(seed)
    a_w, b_w = oc.PRIORS[prior]
    n = np.array(NS, float)[None, :]
    out = {}

    def noise(sd, rate):
        e = sd * rng.standard_normal((n_draw, 3))
        if rate > 0:
            bad = rng.random((n_draw, 3)) < rate
            e = np.where(bad, rng.choice([-1.0, 1.0], (n_draw, 3)) * rng.uniform(0.1, 0.5, (n_draw, 3)), e)
        return e
    for world, tM, tO in (("coincident", dMZ, dOZ), ("constant-only", np.full(3, dMZ.mean()), np.full(3, dOZ.mean()))):
        aH, aZ = rng.uniform(-a_w, a_w, (2, n_draw, 1)); bH, bZ = rng.uniform(-b_w, b_w, (2, n_draw, 1))
        oMH = (1 + bH) * (n + tM + noise(sdH_M, gross[0])) + aH - n
        oOH = (1 + bH) * (n + tO + noise(sdH_O, gross[1])) + aH - n
        oMZ = (1 + bZ) * (n + dMZ + sdZ_M * rng.standard_normal((n_draw, 3))) + aZ - n
        e = errors_batch(oMH, oOH, oMZ)
        eP = e["P transfer (Zhang)"]
        beats_all = np.all([eP < e[c] for c in CONTROLS], axis=0)
        out[world] = {"P_beats_each": {c: float(np.mean(eP < e[c])) for c in CONTROLS},
                      "P_rule_b": float(beats_all.mean()), "P_rule_b_and_d": float(np.mean(beats_all & (eP <= 0.05))),
                      "median_error_P": float(np.median(eP))}
    return out


def post_hoc(dMH, dMZ, dOH, He, z_lm, Hh):
    """Unregistered descriptors, reported as such: no verdict depends on them."""
    diff = dMH - dMZ
    perms = list(itertools.permutations(range(3)))
    raw = [float(np.mean(np.abs(dMH - dMZ[list(p)]))) for p in perms]
    dem = [float(np.sqrt(np.mean(((dMH - dMZ[list(p)]) - np.mean(dMH - dMZ[list(p)])) ** 2))) for p in perms]
    out = dict(difference_Hu_minus_Zhang=diff, mean_difference=float(diff.mean()),
               rms_after_removing_mean=dem[0], permutations=[list(p) for p in perms],
               mae_by_label_permutation=raw, rank_identity_raw=int(1 + sum(v < raw[0] for v in raw[1:])),
               rms_demeaned_by_label_permutation=dem,
               rank_identity_demeaned=int(1 + sum(v < dem[0] for v in dem[1:])),
               permutation_floor_p=1.0 / len(perms))
    # sensitivity to the second hump of a double maximum (candidates with a height within 10 % of the maximum)
    alt = {}
    for dev, lms in (("Zhang", z_lm), ("Hu electron", He)):
        for n in NS:
            m = lms[n]["M"]
            top = m["prominence"] if m.get("prominence") else None
            for c in m.get("candidates", []):
                if abs(c["pos"] - m["pos"]) > 0.03 and top and c["height_below_max"] < 0.10 * top:
                    alt.setdefault(dev, {})[str(n)] = dict(pos=c["pos"], height_below_max=c["height_below_max"],
                                                           primary=m["pos"], primary_prominence=top)
    out["near_degenerate_maxima"] = alt
    if "Zhang" in alt:
        dz = dMZ.copy()
        for n, c in alt["Zhang"].items():
            dz[NS.index(int(n))] = c["pos"] - int(n)
        out["test_with_alternative_Zhang_maximum"] = dict(delta_M_Zhang=dz, errors=errors(dMH, dOH, dz),
                                                          difference_Hu_minus_Zhang=dMH - dz)
    asym = {}
    for dev, lms in (("Hu electron", He), ("Hu hole", Hh), ("Zhang", z_lm)):
        asym[dev] = {}
        for n in NS + (4,):
            o, f = lms[n]["O"], lms[n]["F"]
            if oc.usable(lms[n]["M"]) and oc.usable(o) and f["pos"] is not None:
                asym[dev][str(n)] = dict(rise_pos=o["pos"], rise_slope=o["slope"], fall_pos=f["pos"],
                                         fall_slope=f["slope"], fall_over_rise=abs(f["slope"]) / abs(o["slope"]))
    out["edge_asymmetry"] = asym
    return out


def spacing_check(hv, zv, He, z_lm, alt_zhang_n3=None):
    """Unregistered, suggested by Codex after the provisional table: do the spacings between successive maxima agree?

    Anchored on n = 1 (chosen a priori): r(n) = [M_H(n) - M_H(1)] - [M_Z(n) - M_Z(1)] for n = 2, 3. An offset of
    either gate axis cancels; a scale difference b enters as b (n - 1). Controls: integer spacing, the line through
    Hu's own anchors (nu = 0 and 4), and Hu's own linear extrapolation from n = 1, 2 to n = 3."""
    mh = np.array([He[n]["M"]["pos"] for n in NS]); mz = np.array([z_lm[n]["M"]["pos"] for n in NS])
    r = (mh[1:] - mh[0]) - (mz[1:] - mz[0])
    a0, a4 = He[0]["M"]["pos"], He[4]["M"]["pos"] - 4.0
    slope_anchor = (a4 - a0) / 4.0
    dh = mh - np.array(NS)
    out = dict(spacings_Hu=np.diff(mh), spacings_Zhang=np.diff(mz), residual_anchored_n1=r,
               control_integer_spacing=dh[1:] - dh[0],
               control_anchor_line=dict(slope_per_integer=slope_anchor,
                                        residual_anchored_n1=(dh[1:] - dh[0]) - slope_anchor * np.array([1.0, 2.0]),
                                        residual_unanchored=dh - (a0 + slope_anchor * np.array(NS))),
               control_Hu_linear_extrapolation_n3=float(dh[2] - (2 * dh[1] - dh[0])),
               slope_per_integer=dict(Hu=float(np.polyfit(NS, dh, 1)[0]), Zhang=float(np.polyfit(NS, mz - np.array(NS), 1)[0])),
               scale_sensitivity="a gate-scale difference b between the devices adds b (n - 1): "
                                 "up to 0.02, 0.04 (nominal prior) or 0.06, 0.12 (pessimistic prior) at n = 2, 3",
               zhang_anchor_4=dict(M=z_lm[4]["M"]["pos"], O=z_lm[4]["O"]["pos"]),
               hu_anchor_4=dict(M=He[4]["M"]["pos"], O=He[4]["O"]["pos"]))
    if alt_zhang_n3 is not None:
        out["residual_with_other_Zhang_hump_n3"] = float((mh[2] - mh[0]) - (alt_zhang_n3 - mz[0]))
    if hv is not None:
        k3 = [ALL_N.index(n) for n in NS]
        MH = hv["M"][:, :, 0][:, :, k3].reshape(-1, 3); MZ = zv["M"][:, k3]
        MH = MH[np.isfinite(MH).all(1)]
        rr = ((MH[:, None, 1:] - MH[:, None, :1]) - (MZ[None, :, 1:] - MZ[None, :, :1])).reshape(-1, 2)
        ii = (MH[:, 1:] - MH[:, :1]) - np.array([1.0, 2.0])
        ex = MH[:, 2] - (2 * MH[:, 1] - MH[:, 0])
        dH = MH - np.array(NS, float); sH = np.diff(MH, axis=1); sZ = np.diff(MZ, axis=1)
        gap = (sH[:, None, :] - sZ[None, :, :]).reshape(-1, 2)
        out["extraction_ensemble"] = dict(
            n_Hu_variants=int(len(MH)),
            fraction_Hu_departures_all_positive=float(np.mean((dH > 0).all(1))),
            fraction_Hu_departures_increasing=float(np.mean((np.diff(dH, axis=1) > 0).all(1))),
            Hu_spacing_q05=np.quantile(sH, 0.05, 0), Hu_spacing_q95=np.quantile(sH, 0.95, 0),
            adjacent_spacing_gap_abs_median=np.median(np.abs(gap), 0),
            adjacent_spacing_gap_abs_q95=np.quantile(np.abs(gap), 0.95, 0),
            n_pairs=int(len(rr)), residual_median=np.median(rr, 0), residual_q05=np.quantile(rr, 0.05, 0),
            residual_q95=np.quantile(rr, 0.95, 0), residual_sd=rr.std(0),
            fraction_both_within_0p02=float(np.mean((np.abs(rr) <= 0.02).all(1))),
            fraction_both_within_0p03=float(np.mean((np.abs(rr) <= 0.03).all(1))),
            integer_spacing_residual_median=np.median(ii, 0), integer_spacing_residual_q05=np.quantile(ii, 0.05, 0),
            Hu_linear_extrapolation_n3_median=float(np.median(ex)), Hu_linear_extrapolation_n3_q05_q95=np.quantile(ex, [0.05, 0.95]))
    return out


def fmt(v, nd=3):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:+.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hu"); ap.add_argument("--zhang"); ap.add_argument("--features")
    ap.add_argument("--skip-ensemble", action="store_true")
    ap.add_argument("--reuse-variants", action="store_true",
                    help="reuse the variant landmarks stored by a previous run (hu_variants.npz) instead of recomputing")
    ap.add_argument("--null-sims", type=int, default=2000)
    ap.add_argument("--out", default=str(oc.OUT))
    args = ap.parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    def log(msg):
        print(msg, flush=True)

    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hu = oc.load_hu(args.hu); z = oc.load_zhang(args.zhang)
    E, nu, R = hu["E"], hu["nu"], hu["R"]
    ti = int(np.argmin(z["T_K"]))

    # ---------------------------------------------------------------- default configuration, all modalities
    cfg = dict(oc.HU_DEFAULT)
    e_res = oc.hu_track(E, R, cfg)
    dE, e_ref = oc.hu_shift(nu, e_res, cfg["span"])
    hu_lm = {}
    for name, side in (("electron", +1), ("hole", -1)):
        lms, cur = oc.hu_landmarks(nu, dE, side, null_sims=args.null_sims, corr_width=cfg["gate_smooth"])
        hu_lm[name] = dict(landmarks=lms, sigma_residual_meV=cur["sigma"],
                           untracked_fraction=oc.untracked_fraction(nu, e_res, side))
    z_lm, z_cur = oc.curve_landmarks(z["nu"], z["mu"][ti], "derivative", null_sims=args.null_sims)
    sel = (np.abs(nu) >= 0.5) & (np.abs(nu) <= 3.5)
    hu_info = dict(config=cfg, tracked_fraction=float(np.isfinite(e_res).mean()),
                   resonance_range_eV=[float(np.nanmin(e_res)), float(np.nanmax(e_res))],
                   dE_rms_meV=float(np.sqrt(np.nanmean(dE[sel] ** 2))), dE_range_meV=[float(np.nanmin(dE)), float(np.nanmax(dE))],
                   dE_pseudo_sigma_meV=oc.pseudo_sigma(nu, dE), gate_step_filling=float(np.median(np.diff(nu))),
                   temperature_K=1.7)
    z_info = dict(temperature_K=float(z["T_K"][ti]), n_samples=int(len(z["nu"])),
                  filling_range=[float(z["nu"][0]), float(z["nu"][-1])],
                  mu_pseudo_sigma_meV=oc.pseudo_sigma(z["nu"], z["mu"][ti]), sigma_residual_meV=z_cur["sigma"])
    log(f"Hu default: tracked {hu_info['tracked_fraction']:.3f}, dE rms {hu_info['dE_rms_meV']:.2f} meV, "
        f"pseudo-sigma {hu_info['dE_pseudo_sigma_meV']:.3f} meV")

    def table_rows(lms):
        return {n: dict(M=lms[n]["M"], O=lms[n]["O"], F=lms[n]["F"]) for n in ALL_N}

    tunnel = oc.tunnelling_resets(args.features)
    theory = oc.load_theory_mu_el()

    def envelope(field):
        th = np.full((len(theory), 2, 3), np.nan)
        for i, t in enumerate(theory):
            g = oc.grid_landmarks(t["nu"], t[field])
            for k, n in enumerate(NS):
                th[i, 0, k] = np.nan if g[n]["M"] is None else g[n]["M"] - n
                th[i, 1, k] = np.nan if g[n]["O"] is None else g[n]["O"] - n
        return {w: {str(n): dict(n_valid=int(np.isfinite(th[:, j, k]).sum()),
                                 median=float(np.nanmedian(th[:, j, k])), min=float(np.nanmin(th[:, j, k])),
                                 max=float(np.nanmax(th[:, j, k])),
                                 q25=float(np.nanquantile(th[:, j, k], 0.25)), q75=float(np.nanquantile(th[:, j, k], 0.75)),
                                 fraction_positive=float(np.mean(th[np.isfinite(th[:, j, k]), j, k] > 0)),
                                 fraction_within_0p07=float(np.mean(np.abs(th[np.isfinite(th[:, j, k]), j, k]) <= 0.07)))
                    for k, n in enumerate(NS)} for j, w in enumerate(("M", "O"))}
    theory_env = envelope("mu_el")
    theory_env["unsubtracted_solver_mu"] = envelope("mu")
    theory_env["temperature_K"] = float(theory[0]["T"]); theory_env["members"] = len(theory)
    theory_env["grid_step"] = 0.1

    # Zhang at all temperatures (descriptive): departures and drift per kelvin below 12 K
    zT = np.full((len(z["T_K"]), 2, 3), np.nan)
    for j in range(len(z["T_K"])):
        lms, _ = oc.curve_landmarks(z["nu"], z["mu"][j], "derivative", integers=NS)
        zT[j, 0] = oc.departures(lms, "M"); zT[j, 1] = oc.departures(lms, "O")
    cold = z["T_K"] < 12.0
    drift = {}
    for j, w in enumerate(("M", "O")):
        drift[w] = {}
        for k, n in enumerate(NS):
            ok = cold & np.isfinite(zT[:, j, k])
            tt, dd = z["T_K"][ok], zT[ok, j, k]
            pairs = [(dd[b] - dd[a]) / (tt[b] - tt[a]) for a in range(len(tt)) for b in range(a + 1, len(tt))]
            slope = float(np.median(pairs)) if ok.sum() >= 3 else None          # Theil-Sen: robust to hump swaps
            drift[w][str(n)] = dict(slope_per_K=slope, n_T=int(ok.sum()),
                                    shift_over_2p9K=None if slope is None else slope * 2.9,
                                    range_below_12K=[float(dd.min()), float(dd.max())])
    zhang_T = dict(T_K=z["T_K"], delta_M=zT[:, 0], delta_O=zT[:, 1], drift_below_12K=drift)

    # ------------------------------------------------------------------------------- confirmatory test
    He = hu_lm["electron"]["landmarks"]
    valid_H = [strict(He[n]["M"]) for n in NS]; valid_Z = [strict(z_lm[n]["M"]) for n in NS]
    valid_HO = [oc.usable(He[n]["O"]) for n in NS]
    dMH, dOH = oc.departures(He, "M"), oc.departures(He, "O")
    dMZ, dOZ = oc.departures(z_lm, "M"), oc.departures(z_lm, "O")
    anchors = {"Hu electron": {str(n): dict(M=He[n]["M"]["pos"], O=He[n]["O"]["pos"],
                                            status=He[n]["M"]["status"]) for n in oc.ANCHORS},
               "Hu hole": {str(n): dict(M=hu_lm["hole"]["landmarks"][n]["M"]["pos"],
                                        O=hu_lm["hole"]["landmarks"][n]["O"]["pos"],
                                        status=hu_lm["hole"]["landmarks"][n]["M"]["status"]) for n in oc.ANCHORS},
               "Zhang": {str(n): dict(M=z_lm[n]["M"]["pos"], O=z_lm[n]["O"]["pos"], status=z_lm[n]["M"]["status"])
                         for n in oc.ANCHORS}}
    anchor_dep = []
    for dev, rows in anchors.items():
        for n, r in rows.items():
            if r["status"] in ("valid", "ambiguous"):
                anchor_dep.append(abs(r["M"] - int(n)))
    deciding = "pessimistic" if anchor_dep and max(anchor_dep) > 0.03 else "nominal"
    test = dict(side="electron", n=list(NS), valid_Hu_M=valid_H, valid_Zhang_M=valid_Z, valid_Hu_O=valid_HO,
                delta_M_Hu=dMH, delta_O_Hu=dOH, delta_M_Zhang=dMZ, delta_O_Zhang=dOZ,
                position_difference_Hu_minus_Zhang=dMH - dMZ, deciding_prior=deciding,
                max_anchor_departure=max(anchor_dep) if anchor_dep else None)
    complete = all(valid_H) and all(valid_Z) and all(valid_HO)
    if complete:
        test["errors_default"] = errors(dMH, dOH, dMZ)
        test["expected_sign_ok"] = bool((dMH > 0).all() and (dMZ > 0).all())
        loo = np.array([np.mean(np.delete(dOH, i)) for i in range(3)])
        test["secondary_onset_errors"] = {"P transfer (Zhang onsets)": float(np.mean(np.abs(dOH - dOZ))),
                                          CONTROLS[0]: float(np.mean(np.abs(dOH))),
                                          CONTROLS[1]: float(np.mean(np.abs(dOH - dOZ.mean()))),
                                          CONTROLS[2]: float(np.mean(np.abs(dOH - loo))),
                                          "Zhang onsets vs integer": float(np.mean(np.abs(dOZ)))}
    summary = dict(started_utc=started, protocol="results/optics/PREREG_OPTICS.md + AMENDMENT_1.md",
                   hu=hu_info, zhang=z_info, test=test, anchors=anchors, theory=theory_env, zhang_temperatures=zhang_T,
                   tunnelling=tunnel)

    # --------------------------------------------------------------------------------- uncertainty ensemble
    if not args.skip_ensemble:
        stored = out_dir / "hu_variants.npz"
        if args.reuse_variants and stored.exists():
            with np.load(stored) as f:
                hv = dict(M=f["M"], O=f["O"], untracked=f["untracked"]); zv = dict(M=f["zhang_M"], O=f["zhang_O"])
            log("  reusing stored variant landmarks (hu_variants.npz)")
        else:
            hv = hu_variants(E, nu, R, log)
            zv = zhang_variants(z, ti)
            np.savez_compressed(stored, M=hv["M"], O=hv["O"], untracked=hv["untracked"],
                                integers=np.array(ALL_N), sides=np.array([1, -1]),
                                combos=np.array([json.dumps(c) for c in hv["combos"]]),
                                hps=np.array(hv["hps"], float), zhang_M=zv["M"], zhang_O=zv["O"])
        iN = [ALL_N.index(n) for n in ALL_N]
        var = {}
        for s, name in enumerate(("electron", "hole")):
            var["Hu " + name] = {w: {str(n): dict(n_found=int(np.isfinite(arr[:, :, s, k]).sum()),
                                                  n_variants=int(arr[:, :, s, k].size),
                                                  median=float(np.nanmedian(arr[:, :, s, k])) if np.isfinite(arr[:, :, s, k]).any() else None,
                                                  sd=float(np.nanstd(arr[:, :, s, k])) if np.isfinite(arr[:, :, s, k]).any() else None,
                                                  q05=float(np.nanquantile(arr[:, :, s, k], 0.05)) if np.isfinite(arr[:, :, s, k]).any() else None,
                                                  q95=float(np.nanquantile(arr[:, :, s, k], 0.95)) if np.isfinite(arr[:, :, s, k]).any() else None)
                                     for k, n in zip(iN, ALL_N)} for w, arr in (("M", hv["M"]), ("O", hv["O"]))}
        var["Zhang"] = {w: {str(n): dict(n_found=int(np.isfinite(arr[:, k]).sum()), n_variants=int(arr[:, k].size),
                                         median=float(np.nanmedian(arr[:, k])) if np.isfinite(arr[:, k]).any() else None,
                                         sd=float(np.nanstd(arr[:, k])) if np.isfinite(arr[:, k]).any() else None,
                                         q05=float(np.nanquantile(arr[:, k], 0.05)) if np.isfinite(arr[:, k]).any() else None,
                                         q95=float(np.nanquantile(arr[:, k], 0.95)) if np.isfinite(arr[:, k]).any() else None)
                            for k, n in zip(iN, ALL_N)} for w, arr in (("M", zv["M"]), ("O", zv["O"]))}
        summary["variants"] = var
        summary["variants"]["max_untracked_fraction"] = float(hv["untracked"].max())
        summary["ensemble"] = {p: ensemble(hv, zv, p) for p in oc.PRIORS}
        if complete:
            k3 = [ALL_N.index(n) for n in NS]
            sdH_M = np.nanstd(hv["M"][:, :, 0][:, :, k3].reshape(-1, 3), axis=0)
            sdH_O = np.nanstd(hv["O"][:, :, 0][:, :, k3].reshape(-1, 3), axis=0)
            sdZ_M = np.nanstd(zv["M"][:, k3], axis=0)
            summary["power"] = dict(sd_Hu_M=sdH_M, sd_Hu_O=sdH_O, sd_Zhang_M=sdZ_M,
                                    error_model="standard deviation over the registered extraction variants",
                                    **{p: power(dMZ, dOZ, sdH_M, sdH_O, sdZ_M, p) for p in oc.PRIORS})
            inj = out_dir / "injection.json"
            clause = None
            if inj.exists():
                injd = json.loads(inj.read_text())
                cell = injd["reference_cell"]
                sM = np.sqrt(sdH_M ** 2 + cell["rmse_M_without_gross"] ** 2)
                sO = np.sqrt(sdH_O ** 2 + cell["rmse_O_without_gross"] ** 2)
                gross = (cell["gross_rate_M"], cell["gross_rate_O"])
                summary["power_with_injection_error"] = dict(
                    sd_Hu_M=sM, sd_Hu_O=sO, sd_Zhang_M=sdZ_M, gross_rates=gross, reference_cell=cell,
                    error_model="extraction variants and the core injection error of the reference cell in quadrature; "
                                "gross misassignments at the reference-cell rates, drawn as +-U(0.1, 0.5)",
                    **{p: power(dMZ, dOZ, sM, sO, sdZ_M, p, gross) for p in oc.PRIORS})
                unit = [c for c in injd["cells"] if c["amplitude"] == 1.0]
                over = [dict(width=c["width"], extra_white_noise=c["extra_white_noise"], rmse_M=c["M"]["rmse"],
                             rmse_M_without_gross=c["M"]["rmse_without_gross"], gross_rate_M=c["M"]["gross_rate"])
                        for c in unit]
                clause = dict(threshold=0.05, unit_amplitude_cells=over,
                              n_above=int(sum(c["rmse_M"] > 0.05 for c in over)), n_cells=len(over),
                              n_above_without_gross=int(sum(c["rmse_M_without_gross"] > 0.05 for c in over)))
            e = test["errors_default"]; ens = summary["ensemble"][deciding]
            beats = {c: bool(e["P transfer (Zhang)"] < e[c]) for c in CONTROLS}
            robust = {c: bool(ens["P_win"][c] >= 0.95) for c in CONTROLS}
            if all(beats.values()) and all(robust.values()) and e["P transfer (Zhang)"] <= 0.05:
                verdict = "SUPPORTED"
            elif beats[CONTROLS[0]] and robust[CONTROLS[0]]:
                verdict = "PARTIAL"
            else:
                verdict = "NOT SUPPORTED"
            if clause is not None and clause["n_above"] > 0:
                # the registered resolution clause; it cannot turn a failed comparison into a success
                verdict = "INSUFFICIENT" if verdict == "SUPPORTED" else verdict
                test["resolution_clause"] = dict(triggered=True, **clause)
                test["verdict_note"] = ("the registered INSUFFICIENT clause (injection RMSE of M above 0.05 at unit "
                                        "amplitude) is also met; the protocol did not rank the two negative labels")
            elif clause is not None:
                test["resolution_clause"] = dict(triggered=False, **clause)
            # resolution of a cross-device position difference: extraction scatter and calibration priors
            lim = {}
            n_arr = np.array(NS, float)
            core = None
            if inj.exists():
                core = float(np.median([c["M"]["rmse_without_gross"] for c in injd["cells"] if c["amplitude"] == 1.0]))
            for prior, (a_w, b_w) in oc.PRIORS.items():
                cal = np.sqrt(2.0) * np.sqrt(a_w ** 2 + (b_w * n_arr) ** 2) / np.sqrt(3.0)
                ext = np.sqrt(sdH_M ** 2 + sdZ_M ** 2 + (core or 0.0) ** 2)
                tot = np.sqrt(cal ** 2 + ext ** 2)
                lim[prior] = dict(sd_calibration_difference=cal, sd_extraction_difference=ext, sd_total=tot,
                                  observed_difference=dMH - dMZ, z=(dMH - dMZ) / tot, two_sigma=2.0 * tot)
            summary["limit"] = dict(injection_core_rmse_M=core, **lim)
            test.update(beats_default=beats, robust_95=robust, verdict=verdict,
                        criterion_d_error_le_0p05=bool(e["P transfer (Zhang)"] <= 0.05))
        else:
            test["verdict"] = "INSUFFICIENT"
    if complete:
        summary["post_hoc"] = post_hoc(dMH, dMZ, dOH, He, z_lm, hu_lm["hole"]["landmarks"])
        alt = summary["post_hoc"]["near_degenerate_maxima"].get("Zhang", {}).get("3", {}).get("pos")
        summary["post_hoc"]["spacing_check"] = spacing_check(None if args.skip_ensemble else hv,
                                                             None if args.skip_ensemble else zv, He, z_lm, alt)
    summary["landmarks"] = {"Hu electron": table_rows(He), "Hu hole": table_rows(hu_lm["hole"]["landmarks"]),
                            "Zhang": table_rows(z_lm)}
    summary["seconds"] = round(time.time() - t_start, 1)
    (out_dir / "summary.json").write_text(json.dumps(oc.jsonable(summary), indent=1) + "\n")
    write_table(out_dir / "TABLE.md", oc.jsonable(summary))
    log(f"verdict: {test.get('verdict', 'default only')}   ({summary['seconds']} s)")
    if complete:
        for k, v in test["errors_default"].items():
            log(f"  MAE {k:40s} {v:.3f}")


def write_table(path, s):
    t = s["test"]; L = s["landmarks"]; var = s.get("variants", {})
    lines = ["# Optics study: compact diagnostic table", "",
             "Generated by `scripts/optics_run.py`; every number is in `summary.json`. Positions in filling units;",
             "departure δ = |landmark| − n (positive = away from charge neutrality). M = maximum of the",
             "incompressibility signal, O = its steepest rise (onset). ± is the standard deviation over the registered",
             "extraction variants (gate calibration not included).", "",
             "## Landmark departures per integer neighbourhood", "",
             "| source (quantity) | landmark | n = 1 | n = 2 | n = 3 | anchor ν = 0 | anchor ν = 4 |", "|---|---|---|---|---|---|---|"]

    def cell(dev, w, n):
        lm = L[dev][str(n)][w]
        if n == 0 and w == "O":
            return "—"                       # no charge-neutrality side of the maximum at nu = 0
        if lm["pos"] is None or lm["status"] not in ("valid", "ambiguous"):
            return lm["status"]
        txt = f"{lm['pos'] - n:+.3f}"
        sd = var.get(dev, {}).get(w, {}).get(str(n), {}).get("sd")
        if sd is not None:
            txt += f" ± {sd:.3f}"
        return txt + (" (ambiguous)" if lm["status"] == "ambiguous" else "")
    for dev, label in (("Hu electron", "Hu, electron side (optical proxy ΔE, 1.7 K)"),
                       ("Hu hole", "Hu, hole side (optical proxy ΔE, 1.7 K)"),
                       ("Zhang", f"Zhang, electron side (dμ/dν, {s['zhang']['temperature_K']:.1f} K)")):
        for w in ("M", "O"):
            lines.append(f"| {label} | {w} | " + " | ".join(cell(dev, w, n) for n in (1, 2, 3, 0, 4)) + " |")
    th = s["theory"]
    for w in ("M", "O"):
        lines.append(f"| IPT library μ_el ({th['members']} members, {th['temperature_K']:.1f} K, grid 0.1; median [min, max]) | {w} | " +
                     " | ".join(f"{th[w][str(n)]['median']:+.2f} [{th[w][str(n)]['min']:+.2f}, {th[w][str(n)]['max']:+.2f}]"
                                for n in (1, 2, 3)) + " | — | — |")
    for key, dev in s["tunnelling"].items():
        r = dev["resets"]

        def tc(n):
            row = r[str(n)]
            return f"{row['pos'] - n:+.2f} ± 0.05" if row["status"] == "valid" else row["status"]
        lines.append(f"| {dev['label']} tunnelling (ridge-jump reset, grid 0.1) | reset | " +
                     " | ".join(tc(n) for n in (1, 2, 3, 0, 4)) + " |")
    lines += ["", "## Registered confirmatory test (electron side, n = 1, 2, 3; target = Hu maxima)", ""]
    if "errors_default" in t:
        ens = s.get("ensemble", {})
        lines += ["| predictor of δ_M(Hu) | MAE, default | ensemble median [5 %, 95 %] | P beats it: nominal prior | pessimistic prior |",
                  "|---|---|---|---|---|"]
        for k, v in t["errors_default"].items():
            e = ens.get(t["deciding_prior"], {})
            q = e.get("error_q05_q95", {}).get(k); med = e.get("median_error", {}).get(k)
            rng = f"{med:.3f} [{q[0]:.3f}, {q[1]:.3f}]" if q else "—"
            if k.startswith("P "):
                lines.append(f"| **{k}** | **{v:.3f}** | {rng} | — | — |")
            else:
                a = ens.get("nominal", {}).get("P_win", {}).get(k); b = ens.get("pessimistic", {}).get("P_win", {}).get(k)
                lines.append(f"| {k} | {v:.3f} | {rng} | {a:.3f} | {b:.3f} |" if a is not None else f"| {k} | {v:.3f} | — | — | — |")
        if t.get("verdict_note"):
            lines += ["", "Note: " + t["verdict_note"] + "."]
        lines += ["", f"Verdict by the registered rule: **{t.get('verdict')}** (deciding calibration prior: "
                  f"{t['deciding_prior']}; largest anchor departure {t['max_anchor_departure']:.3f}). "
                  "Ensemble intervals are for the deciding prior; a variant that cannot be computed counts as a loss for P."]
        so = t.get("secondary_onset_errors")
        if so:
            lines += ["", "Secondary (onset landmark, same target device): " + "; ".join(f"{k} {v:.3f}" for k, v in so.items()) + "."]
        rc = t.get("resolution_clause")
        if rc:
            lines += ["", f"Registered resolution clause (injection RMSE of M above 0.05 at unit amplitude): "
                      f"{rc['n_above']} of {rc['n_cells']} unit-amplitude cells ({rc['n_above_without_gross']} without "
                      "gross misassignments)."]
        for key, label in (("power", "extraction scatter only"), ("power_with_injection_error", "with the injection error")):
            pw = s.get(key)
            if pw:
                lines += ["", f"Power of the registered rule (b)+(d) if the positions truly coincided ({label}): "
                          f"{pw['nominal']['coincident']['P_rule_b_and_d']:.2f} (nominal prior), "
                          f"{pw['pessimistic']['coincident']['P_rule_b_and_d']:.2f} (pessimistic); false-pass rate if only "
                          f"a constant offset were shared: {pw['nominal']['constant-only']['P_rule_b_and_d']:.3f}, "
                          f"{pw['pessimistic']['constant-only']['P_rule_b_and_d']:.3f}."]
        lim = s.get("limit")
        if lim:
            lines += ["", "Resolution of a Hu − Zhang position difference (1σ; extraction and calibration): nominal prior "
                      + ", ".join(f"{v:.3f}" for v in lim["nominal"]["sd_total"]) + "; pessimistic prior "
                      + ", ".join(f"{v:.3f}" for v in lim["pessimistic"]["sd_total"])
                      + " (n = 1, 2, 3). Observed differences " + ", ".join(f"{v:+.3f}" for v in lim["nominal"]["observed_difference"]) + "."]
        sp = s.get("post_hoc", {}).get("spacing_check")
        if sp:
            lines += ["", "Post hoc (not registered): spacings of successive maxima Hu "
                      f"{sp['spacings_Hu'][0]:.3f}, {sp['spacings_Hu'][1]:.3f}; Zhang {sp['spacings_Zhang'][0]:.3f}, "
                      f"{sp['spacings_Zhang'][1]:.3f}; residual anchored on n = 1: {sp['residual_anchored_n1'][0]:+.3f}, "
                      f"{sp['residual_anchored_n1'][1]:+.3f}; with the other hump of Zhang's double maximum at n = 3: "
                      f"{sp.get('residual_with_other_Zhang_hump_n3', float('nan')):+.3f}; Hu's own linear extrapolation to "
                      f"n = 3: {sp['control_Hu_linear_extrapolation_n3']:+.3f}."]
            en = sp.get("extraction_ensemble")
            if en:
                lines += ["", f"Across the {en['n_Hu_variants']} computable Hu variants the three departures of the maxima "
                          f"are all positive in {en['fraction_Hu_departures_all_positive']:.3f} and increasing with n in "
                          f"{en['fraction_Hu_departures_increasing']:.3f}; Hu spacings span "
                          f"{en['Hu_spacing_q05'][0]:.3f}–{en['Hu_spacing_q95'][0]:.3f} (1→2) and "
                          f"{en['Hu_spacing_q05'][1]:.3f}–{en['Hu_spacing_q95'][1]:.3f} (2→3) at 5–95 %; median absolute "
                          f"spacing gap to Zhang {en['adjacent_spacing_gap_abs_median'][0]:.3f}, "
                          f"{en['adjacent_spacing_gap_abs_median'][1]:.3f}."]
    else:
        lines.append("Not evaluable: fewer than three valid landmarks.")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
