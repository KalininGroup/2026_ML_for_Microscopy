"""Acquisition feedback: what the data say about the microscope and the next run.

Everything here is measured from the frames of the current run, using only
the cell metric and the refined geometry:

- signal gain of integrating at predicted positions, and the dose-equivalent
  gain of Poisson profile fitting over aperture summation;
- camera-length calibration and the corrected value to enter;
- beam-centre stability (drift over the run);
- elliptical distortion of the diffraction pattern (projector lens astigmatism);
- hit rate, saturation and frames near zone axes (dynamical scattering);
- preferred orientation of the crystals (missing-wedge risk);
- reflections per frame as a function of the precession angle;
- completeness as a function of the number of frames, and how many are needed.
"""

from __future__ import annotations

import numpy as np

from .index import excitation
from .pseudosym import canonical


# ---------------------------------------------------------------- signal
def signal_gain(tables) -> dict:
    """Usable reflections vs the spot finder, and profile fitting vs aperture summation."""
    n_ml, n_found, n_new = [], [], []
    ratio = []
    for t in tables:
        snr = t.I / t.sigma
        good = np.isfinite(snr) & (snr > 3)
        n_ml.append(int(good.sum()))
        n_found.append(int(t.observed.sum()))
        n_new.append(int((good & ~t.observed).sum()))
        if t.sigma_box is not None:
            ok = np.isfinite(t.sigma_box) & np.isfinite(t.sigma) & (t.sigma > 0) & np.isfinite(snr)
            weak = ok & (np.abs(snr) < 10)           # where the method matters: weak reflections
            ratio += list((t.sigma_box[weak] / t.sigma[weak]) ** 2)
    if not n_ml:
        return {}
    n_ml, n_found = np.array(n_ml), np.array(n_found)
    out = {
        "frames": len(n_ml),
        "median_usable_per_frame": float(np.median(n_ml)),
        "median_spots_found_per_frame": float(np.median(n_found)),
        "median_new_reflections_per_frame": float(np.median(n_new)),
        "usable_gain": float(np.median(n_ml / np.maximum(n_found, 1))),
    }
    if ratio:
        r = np.array(ratio)
        out.update({"dose_equivalent_gain_weak": float(np.median(r)),
                    "dose_equivalent_gain_iqr": [float(np.percentile(r, 25)), float(np.percentile(r, 75))],
                    "n_weak_reflections": int(r.size)})
    return out


# ---------------------------------------------------------------- geometry
def beam_centre(indexings) -> dict:
    """Spread and linear drift of the refined beam centre in frame order."""
    c = np.array([ix.center for ix in indexings])
    if len(c) < 3:
        return {}
    med = np.median(c, 0)
    d = np.hypot(*(c - med).T)
    out = {"n_frames": len(c), "median_px": [float(v) for v in med],
           "spread_px": float(np.median(d) * 1.4826),
           "max_offset_px": float(d.max()),
           "range_px": [float(v) for v in c.max(0) - c.min(0)]}
    if len(c) >= 20:                     # a trend needs enough frames in time order
        k = np.arange(len(c))
        slope = [np.polyfit(k, c[:, i], 1)[0] for i in range(2)]
        out.update({"drift_px_per_100_frames": float(np.hypot(*slope) * 100),
                    "drift_total_px": float(np.hypot(*slope) * (len(c) - 1))})
    return out


def _joint_fit(per, iters: int = 60, E0=None):
    """Global ellipticity E (symmetric, traceless) jointly with a similarity per frame.

    Model per spot: O = (a_k I + b_k J) P + E P, with J the 90° rotation. Each frame's
    scale and in-plane rotation (a_k, b_k) are free, so an elongated spot pattern cannot
    hide part of the distortion in them. Solved by alternating least squares.
    Returns (e1, e2), per-frame (a, b) and the residual sum of squares.
    """
    e1, e2 = (0.0, 0.0) if E0 is None else E0
    ab = np.zeros((len(per), 2))
    for _ in range(iters):
        ue, ve = [], []
        for k, (P, O) in enumerate(per):
            EP = np.column_stack([e1 * P[:, 0] + e2 * P[:, 1], e2 * P[:, 0] - e1 * P[:, 1]])
            r = O - EP
            JP = np.column_stack([-P[:, 1], P[:, 0]])
            n2 = (P ** 2).sum()
            ab[k] = ((r * P).sum() / n2, (r * JP).sum() / n2)
            u = O - ab[k, 0] * P - ab[k, 1] * JP
            ue.append(u)
            ve.append(P)
        U, V = np.vstack(ue), np.vstack(ve)
        c1 = np.column_stack([V[:, 0], -V[:, 1]]).ravel()     # d/de1
        c2 = np.column_stack([V[:, 1], V[:, 0]]).ravel()      # d/de2
        X = np.column_stack([c1, c2])
        new = np.linalg.lstsq(X, U.ravel(), rcond=None)[0]
        done = np.abs(new - (e1, e2)).max() < 1e-7
        e1, e2 = float(new[0]), float(new[1])
        if done:
            break
    rss = 0.0
    for k, (P, O) in enumerate(per):
        JP = np.column_stack([-P[:, 1], P[:, 0]])
        EP = np.column_stack([e1 * P[:, 0] + e2 * P[:, 1], e2 * P[:, 0] - e1 * P[:, 1]])
        rss += ((O - ab[k, 0] * P - ab[k, 1] * JP - EP) ** 2).sum()
    return (e1, e2), ab, rss


def _similarity_rss(P, O, e=(0.0, 0.0)):
    """Residual of one frame after its own best similarity, with a fixed ellipticity e."""
    e1, e2 = e
    EP = np.column_stack([e1 * P[:, 0] + e2 * P[:, 1], e2 * P[:, 0] - e1 * P[:, 1]])
    r = O - EP
    JP = np.column_stack([-P[:, 1], P[:, 0]])
    n2 = (P ** 2).sum()
    a, b = (r * P).sum() / n2, (r * JP).sum() / n2
    return float(((r - a * P - b * JP) ** 2).sum())


def ellipticity(indexings, cell, exp, n_boot: int = 100, seed: int = 0) -> dict:
    """Elliptical distortion of the diffraction pattern from all indexed spots.

    Ellipticity is reported as (major - minor) / mean axis. The fit is joint: a global
    symmetric traceless distortion plus a free scale and in-plane rotation per frame.
    Uncertainty from a bootstrap over frames; benefit from leave-one-frame-out.
    """
    per = []
    for ix in indexings:
        ok = ix.indexed
        if ix.xy is None or len(ix.xy) != len(ok) or ok.sum() < 6:
            continue
        g = ix.hkl[ok] @ cell.reciprocal.T @ ix.R.T
        per.append((g[:, :2] / exp.calibration, ix.xy[ok] - ix.center))
    if len(per) < 2 or sum(len(p) for p, _ in per) < 30:
        return {}
    (e1, e2), _, _ = _joint_fit(per)
    mag = float(np.hypot(e1, e2))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        j = rng.integers(0, len(per), len(per))
        (b1, b2), _, _ = _joint_fit([per[i] for i in j], iters=30, E0=(e1, e2))
        boot.append(2 * np.hypot(b1, b2))
    before = after = 0.0
    n = 0
    for k in range(len(per)):
        ek, _, _ = _joint_fit([p for i, p in enumerate(per) if i != k], iters=30, E0=(e1, e2))
        P, O = per[k]
        before += _similarity_rss(P, O)
        after += _similarity_rss(P, O, ek)
        n += len(P)
    return {"ellipticity_percent": 200 * mag,
            "ellipticity_sd_percent": 100 * float(np.std(boot)),
            "major_axis_deg": float(np.degrees(0.5 * np.arctan2(e2, e1)) % 180),
            "n_spots": int(sum(len(p) for p, _ in per)), "n_frames": len(per),
            "rms_before_px": float(np.sqrt(before / n / 2)),
            "rms_after_correction_px": float(np.sqrt(after / n / 2))}


# ---------------------------------------------------------------- orientations
def _nearest_zone(u, cell, nmax: int = 3):
    rng = np.arange(-nmax, nmax + 1)
    U = np.array(np.meshgrid(rng, rng, rng, indexing="ij")).reshape(3, -1).T
    U = U[(np.abs(U).sum(1) > 0) & (np.gcd.reduce(np.abs(U), axis=1) == 1)]
    D = U @ cell.direct.T
    cos = np.abs(D @ u) / np.linalg.norm(D, axis=1)
    i = int(cos.argmax())
    return "[" + " ".join(str(int(v)) for v in U[i]) + "]", float(np.degrees(np.arccos(min(cos[i], 1))))


def orientations(indexings, cell, dyn_angle: float = 2.0, cone_deg: float = 30.0,
                 flips=None, op=None) -> dict:
    """Zone-axis frames and preferred orientation of the beam in the crystal frame.

    flips/op: the A/B decision per frame. A frame relabelled h -> P h has its beam direction
    [uvw] mapped to P^-T [uvw], so every frame is expressed in the same, merged labelling.
    """
    if len(indexings) < 3:
        return {}
    za = np.array([ix.zone_angle_deg for ix in indexings])
    b = np.array([ix.R.T @ np.array([0.0, 0.0, 1.0]) for ix in indexings])   # beam, crystal frame
    if flips is not None and op is not None and any(flips):
        A = cell.direct                                   # cartesian = A @ [uvw]
        M = A @ np.linalg.inv(np.asarray(op, float)).T @ np.linalg.inv(A)
        b = np.array([M @ v if f else v for v, f in zip(b, flips)])
        b /= np.linalg.norm(b, axis=1, keepdims=True)
    T = b.T @ b / len(b)                     # axial orientation tensor (sign-free)
    w, V = np.linalg.eigh(T)
    u = V[:, -1]
    cos = np.abs(b @ u)
    frac = float((cos > np.cos(np.radians(cone_deg))).mean())
    uniform = 1 - np.cos(np.radians(cone_deg))
    zone, off = _nearest_zone(u, cell)
    # Bingham's test of uniformity for axial data: S = 15 n / 2 * sum (lambda_i - 1/3)^2 ~ chi2(5)
    from scipy.stats import chi2
    S = 7.5 * len(b) * float(((w - 1 / 3) ** 2).sum())
    return {"n_frames": len(b),
            "bingham_statistic": S, "uniformity_p_value": float(chi2.sf(S, 5)),
            "frames_near_zone_axis": int((za < dyn_angle).sum()),
            "fraction_near_zone_axis": float((za < dyn_angle).mean()),
            "orientation_tensor_eigenvalues": [float(v) for v in w[::-1]],
            "preferred_axis_cartesian": [float(v) for v in u],
            "preferred_zone": zone, "preferred_zone_offset_deg": off,
            "fraction_within_cone": frac, "cone_deg": cone_deg,
            "fraction_within_cone_if_random": float(uniform),
            "enrichment": float(frac / uniform)}


def precession_scan(indexings, cell, exp, group, angles=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
                    max_frames: int = 150, seed: int = 0) -> dict:
    """What the same crystal orientations would give at other precession angles.

    For each angle: reflections fully swept by the precession on the detector per frame
    (|s| within the precession band and |g| < 2 R0, the precession circle), the resulting
    resolution limit, and the mean number of reflections two frames share, which is what
    the A/B decision feeds on.
    """
    from dataclasses import replace
    if not indexings:
        return {}
    idx = indexings[:: max(1, len(indexings) // max_frames)]
    angles = tuple(sorted(set(angles) | {float(exp.precession_deg)}))
    ny, nx = exp.shape
    H, G = cell.hkl_table(np.hypot(nx, ny) / 2 * exp.calibration * 1.02)
    counts = {a: [] for a in angles}
    keysets = {a: [] for a in angles}
    for ix in idx:
        g = G @ ix.R.T
        xy = ix.center + g[:, :2] / (exp.calibration * ix.scale)
        on = (xy[:, 0] >= 0) & (xy[:, 0] < nx) & (xy[:, 1] >= 0) & (xy[:, 1] < ny)
        on &= np.hypot(*(xy - ix.center).T) > exp.beam_stop_px
        gn = np.linalg.norm(g, axis=1)
        for a in angles:
            ea = replace(exp, precession_deg=a)
            s, tol = excitation(g, ea)
            sel = on & (np.abs(s) < tol) & (gn < 0.98 * 2 * ea.r0)
            counts[a].append(int(sel.sum()))
            keysets[a].append(np.unique(canonical(H[sel], group)))
    rng = np.random.default_rng(seed)
    n = len(idx)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if len(pairs) > 2000:
        pairs = [pairs[k] for k in rng.choice(len(pairs), 2000, replace=False)]
    shared = {a: float(np.mean([np.intersect1d(keysets[a][i], keysets[a][j], assume_unique=True).size
                                for i, j in pairs])) if pairs else None for a in angles}
    rmax = np.hypot(nx, ny) / 2 * exp.calibration
    dmin = {a: float(1 / min(0.98 * 2 * replace(exp, precession_deg=a).r0, rmax)) for a in angles}
    med = {a: float(np.median(v)) for a, v in counts.items()}
    cur = med[float(exp.precession_deg)]
    sc = shared[float(exp.precession_deg)]
    return {"angles_deg": list(angles), "median_reflections_per_frame": [med[a] for a in angles],
            "current_deg": exp.precession_deg,
            "relative_to_current": [med[a] / cur if cur else None for a in angles],
            "mean_shared_between_two_frames": [shared[a] for a in angles],
            "shared_relative_to_current": [shared[a] / sc if sc else None for a in angles],
            "d_min_angstrom": [dmin[a] for a in angles],
            "frames_used": len(idx)}


# ---------------------------------------------------------------- completeness
def completeness_curve(merge_input, n_possible: int, n_orders: int = 5, seed: int = 0) -> dict:
    """Completeness vs number of merged frames, fitted with c(n) = c_max (1 - exp(-n / n0))."""
    from scipy.optimize import curve_fit

    if merge_input is None or not n_possible:
        return {}
    frames, keys, obs = merge_input
    nf = len(frames)
    if nf < 4:
        return {}
    per_frame = [np.unique(obs.key[obs.frame == i]) for i in range(nf)]
    rng = np.random.default_rng(seed)
    ns = np.unique(np.linspace(1, nf, min(nf, 25)).astype(int))
    curves = []
    for _ in range(n_orders):
        order = rng.permutation(nf)
        seen = np.zeros(len(keys), bool)
        c, j = [], 0
        for i, f in enumerate(order, start=1):
            seen[per_frame[f]] = True
            if j < len(ns) and i == ns[j]:
                c.append(seen.sum() / n_possible)
                j += 1
        curves.append(c)
    c = np.mean(curves, 0)
    out = {"n_frames": ns.tolist(), "completeness": [float(v) for v in c]}
    try:
        (cmax, n0), _ = curve_fit(lambda n, a, b: a * (1 - np.exp(-n / b)), ns, c,
                                  p0=[min(1.0, c[-1] * 1.2), max(nf / 2, 1)],
                                  bounds=([0, 0.1], [1.0, 1e6]))
        out.update({"fitted_max_completeness": float(cmax), "fitted_n0": float(n0)})
        for target in (0.8, 0.9):
            key = f"frames_for_{int(target * 100)}pct"
            out[key] = float(-n0 * np.log(1 - target / cmax)) if target < cmax else None
    except (RuntimeError, ValueError):
        pass
    return out


# ---------------------------------------------------------------- driver
def analyse(s) -> dict:
    """All feedback for a finished pipeline Session."""
    res = list(s.results.values())
    rs = [r for r in sorted(res, key=lambda r: r.frame) if r.indexing is not None and r.indexing.ok]
    ixs = [r.indexing for r in rs]
    flips = [bool(s.decisions[r.frame].flip) if r.frame in s.decisions else False for r in rs]
    tables = [r.table for r in res if r.table is not None]
    q = [r.quality for r in res]
    reasons = [x.reason for x in q]
    out = {
        "frames": {"total": len(q), "kept": int(sum(x.keep for x in q)),
                   "hit_rate": float(np.mean([x.keep for x in q])) if q else None,
                   "saturated": int(sum(r == "saturated" for r in reasons)),
                   "unreadable": int(sum(str(r).startswith("error") for r in reasons))},
        "signal": signal_gain(tables),
        "calibration": {},
        "beam_centre": beam_centre(ixs),
        "ellipticity": ellipticity(ixs, s.cell, s.exp),
        "orientations": orientations(ixs, s.cell, s.params.dyn_angle_deg, flips=flips, op=s.op),
        "precession": precession_scan(ixs, s.cell, s.exp, s.merge_group),
        "completeness_curve": completeness_curve(
            s.merge_input, (s.stats.get("completeness") or {}).get("n_possible", 0)),
    }
    cal = s.calibration or {}
    if cal.get("n_frames"):
        sc = cal["scale"]
        mad = cal.get("scale_mad")
        se = 1.2533 * mad / np.sqrt(cal["n_frames"]) if mad is not None and np.isfinite(mad) else np.nan
        out["calibration"] = {"scale": sc, "scale_mad": mad, "n_frames": cal["n_frames"],
                              "camera_length_error_percent": 100 * (sc - 1),
                              "standard_error_percent": 100 * se,
                              "nominal_calibration": s.exp.calibration,
                              "suggested_calibration": s.exp.calibration * sc}
    out["recommendations"] = recommendations(out)
    return out


def recommendations(fb: dict) -> list[str]:
    """Plain-language advice for the operator, each backed by a number above."""
    rec = []
    sig = fb.get("signal") or {}
    if sig.get("usable_gain") and sig.get("median_spots_found_per_frame"):
        txt = (f"Signal: integrating at predicted positions gives {sig['usable_gain']:.1f}× the reflections "
               f"the spot finder sees ({sig['median_usable_per_frame']:.0f} vs "
               f"{sig['median_spots_found_per_frame']:.0f} per frame, I/σ > 3).")
        if sig.get("dose_equivalent_gain_weak", 0) > 1.05:
            txt += (f" For weak reflections, Poisson profile fitting reaches the precision of summation "
                    f"integration with about {1 / sig['dose_equivalent_gain_weak']:.0%} of the electron dose "
                    f"(dose-equivalent gain {sig['dose_equivalent_gain_weak']:.1f}×, from the error model): "
                    f"less beam damage for a beam-sensitive organic crystal.")
        rec.append(txt)
    cal = fb.get("calibration") or {}
    err, se = cal.get("camera_length_error_percent", 0), cal.get("standard_error_percent", np.nan)
    if cal and abs(err) > 0.1 and np.isfinite(se) and abs(err) > 2 * se:
        rec.append(f"Calibration: the camera constant is off by {err:+.2f} ± {se:.2f} % "
                   f"({cal['n_frames']} frames). Use {cal['suggested_calibration']:.6f} Å⁻¹/px instead of "
                   f"{cal['nominal_calibration']:.6f}.")
    el = fb.get("ellipticity") or {}
    if el and el["n_frames"] >= 10 and el["ellipticity_percent"] > 2 * el["ellipticity_sd_percent"] \
            and el["ellipticity_percent"] > 0.2:
        rec.append(f"Distortion: the pattern is elliptical by {el['ellipticity_percent']:.2f} ± "
                   f"{el['ellipticity_sd_percent']:.2f} % (major axis {el['major_axis_deg']:.0f}° from x). "
                   f"Correct the projector/intermediate-lens astigmatism or calibrate it; correcting it in "
                   f"software lowers spot residuals from {el['rms_before_px']:.2f} to "
                   f"{el['rms_after_correction_px']:.2f} px (cross-validated).")
    bc = fb.get("beam_centre") or {}
    if bc and bc.get("max_offset_px", 0) > 10:
        txt = (f"Beam position: the direct beam moves up to {bc['max_offset_px']:.0f} px between frames "
               f"(typical offset {bc['spread_px']:.0f} px). In serial ED this usually means the descan does "
               f"not fully compensate the beam shift. ReIndexED refines the centre per frame, but a better "
               f"descan keeps more of the pattern on the detector.")
        if bc.get("drift_total_px", 0) > 5:
            txt += f" There is also a slow drift of {bc['drift_total_px']:.0f} px over the run."
        rec.append(txt)
    fr = fb.get("frames") or {}
    if fr.get("hit_rate") is not None and fr["hit_rate"] < 0.7:
        rec.append(f"Hit rate: only {fr['hit_rate']:.0%} of frames contain an indexable crystal. "
                   f"Better crystal tracking or a denser grid would save beam time.")
    if fr.get("saturated"):
        rec.append(f"Exposure: {fr['saturated']} frames saturated. Shorten the exposure or use a beam stop.")
    ori = fb.get("orientations") or {}
    if ori and ori["n_frames"] >= 10 and ori.get("fraction_near_zone_axis", 0) > 0.1:
        rec.append(f"Dynamical scattering: {ori['fraction_near_zone_axis']:.0%} of frames lie within 2° of a "
                   f"low-index zone axis. Tilting a few degrees off-axis gives more kinematical intensities.")
    if ori and ori["n_frames"] >= 10 and ori["uniformity_p_value"] < 0.01 and ori.get("enrichment", 1) > 1.5:
        rec.append(f"Preferred orientation: {ori['fraction_within_cone']:.0%} of frames look down within "
                   f"{ori['cone_deg']:.0f}° of {ori['preferred_zone']} (random: "
                   f"{ori['fraction_within_cone_if_random']:.0%}; Bingham test p = "
                   f"{ori['uniformity_p_value']:.1e}). The crystals lie flat on the grid, so reflections along "
                   f"that axis are missing. Tilt the stage or change the support to fill the missing wedge.")
    pr = fb.get("precession") or {}
    if pr.get("relative_to_current"):
        ang = pr["angles_deg"]
        i0 = ang.index(pr["current_deg"])
        better = [i for i, a in enumerate(ang) if a > pr["current_deg"] and pr["relative_to_current"][i]]
        if better:
            i = better[0]
            txt = (f"Precession: with these same crystal orientations, raising the semi-angle from "
                   f"{ang[i0]:g}° to {ang[i]:g}° would sweep {pr['relative_to_current'][i]:.1f}× the reflections "
                   f"per frame ({pr['median_reflections_per_frame'][i0]:.0f} → "
                   f"{pr['median_reflections_per_frame'][i]:.0f}) and extend fully precessed data from "
                   f"{pr['d_min_angstrom'][i0]:.2f} to {pr['d_min_angstrom'][i]:.2f} Å.")
            sh = pr.get("mean_shared_between_two_frames") or []
            if len(sh) > i and sh[i0] is not None and sh[i] is not None and len(sh) > i0:
                txt += (f" Two frames would share {sh[i]:.0f} reflections instead of {sh[i0]:.0f}, which is "
                        f"what each A/B decision feeds on.")
            txt += (" The added reflections are mostly weak, high-resolution ones; the practical limit is "
                    "the alignment of the precession pivot point.")
            rec.append(txt)
    cc = fb.get("completeness_curve") or {}
    if cc.get("fitted_max_completeness") is not None:
        txt = (f"Frames needed: completeness levels off at about {cc['fitted_max_completeness']:.0%} "
               f"with this orientation spread")
        if cc.get("frames_for_90pct"):
            txt += f"; about {cc['frames_for_90pct']:.0f} merged frames reach 90 %."
        else:
            txt += "; 90 % is out of reach without new orientations."
        rec.append(txt)
    return rec
