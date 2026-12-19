"""Run every step on one field and return a summary row."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import core as C
from . import report as R
from .config import DEFAULTS
from .io import load, resolve_base, same_grid


def _log(msg):
    print(f"  {msg}", flush=True)



def registration_evidence_provenance(cfg):
    reg = cfg.get("registration", {})
    method = reg.get("method", "unknown")
    has_afm = bool(cfg.get("afm_trace"))

    fit = [reg["target"]] if method == "match" else []
    families = {C._registration_family(c) for c in fit}
    families.discard("UNKNOWN")

    channels = [("SEM SE", False)]

    href = cfg.get("height_ref")
    if href:
        channels.append((href["label"], False))

    channels += [
        (ch["name"], ch.get("same_scan_as_afm", False))
        for ch in cfg.get("material", [])
    ]

    roles = {}

    for name, same_scan in channels:
        family = C._registration_family(name)

        if not has_afm:
            role = "NO_AFM"
        elif name in fit:
            role = "FIT_CHANNEL"
        elif family in families:
            role = "FIT_FAMILY"
        elif same_scan:
            role = "SAME_AFM_SCAN"
        elif method == "package_json":
            role = "PACKAGE_FIT_UNKNOWN"
        else:
            role = "CORROBORATION_CANDIDATE"

        eligible = (
            has_afm
            and family != "UNKNOWN"
            and role in (
                "PACKAGE_FIT_UNKNOWN",
                "CORROBORATION_CANDIDATE"
            )
        )

        roles[name] = dict(
            family=family,
            role=role,
            corroboration_eligible=eligible,
            independent_validation_established=False
        )

    return dict(
        method=method,
        has_afm=has_afm,
        fit_channels=fit,
        fit_provenance_known=has_afm and method in ("stage", "match"),
        independent_validation_established=False,
        channels=roles
    )


def run_field(name, cfg, root, out, fast=False):
    t0 = time.time()
    P = {**DEFAULTS, **cfg.get("params", {})}
    base = resolve_base(root, cfg["base"])
    od = Path(out) / name; od.mkdir(parents=True, exist_ok=True)
    S = dict(field=name, sample=cfg["sample"], data_notes=" | ".join(cfg.get("notes", [])))

    # ---- reference grid (SEM SE)
    ref_img, ref, _ = load(base / cfg["ref"], block=cfg.get("ref_block", 1))
    S.update(ref_fov_um=round(ref.width, 1), ref_px_nm=round(ref.dx * 1e3, 1))
    _log(f"reference: {ref.nx}x{ref.ny} px, {ref.width:.1f} um, {ref.dx*1e3:.1f} nm/px")

    # ---- material channels resampled onto the reference grid (raw values)
    raw_maps = {}
    for ch in cfg.get("material", []):
        if "fraction" in ch:
            num, gn, _ = load(base / ch["fraction"][0]); den, _, _ = load(base / ch["fraction"][1]); a, g = num / (num + den), gn
        else:
            a, g, _ = load(base / ch["path"])
        raw_maps[ch["name"]] = a if (ch.get("grid") == "ref" or same_grid(g, ref)) else C.to_grid(a, C.stage_transform(g, ref), ref_img.shape)

    # ---- AFM: load, crop, level, noise, registration, features
    afm_lv = feats = T = noise_um = None; crop = 0; afm_on_ref = None
    if cfg.get("afm_trace"):
        afm_full, g_afm, _ = load(base / cfg["afm_trace"], to_um=True)
        rt_full = load(base / cfg["afm_retrace"], to_um=True)[0] if cfg.get("afm_retrace") else None
        n0 = C.noise_from_rows(C.level(afm_full, 1, 2.5)[0])
        crop = P["crop_top_px"] if P["crop_top_px"] != "auto" else C.auto_crop_rows(afm_full, n0)
        afm = afm_full.copy(); afm[:crop] = np.nan
        afm_lv, bg = C.level(afm, P["level_order"], P["level_clip"])
        if rt_full is not None:
            rt = rt_full.copy(); rt[:crop] = np.nan
            noise_um, noise_img = C.noise_from_pair(afm_lv, C.level(rt, P["level_order"], P["level_clip"])[0], hp_px=P.get("noise_hp_px"))
            S["noise_method"] = cfg.get("retrace_label", "trace-retrace")
        else:
            noise_um = C.noise_from_rows(afm_lv)
            noise_img = np.random.default_rng(0).normal(0, noise_um, afm_lv.shape); noise_img[~np.isfinite(afm_lv)] = np.nan
            S["noise_method"] = "adjacent rows (no retrace)"
        # registration onto the reference grid (before features, because 'match' corrects the AFM pixel size)
        reg = cfg["registration"]
        if reg["method"] == "package_json":
            T = C.package_transform(base / reg["path"])
        elif reg["method"] == "match":
            T, minfo = C.match_register(afm_lv, raw_maps[reg["target"]], ref, reg["scales"], hp_um=reg.get("hp_um", 5.0))
            g_meta = g_afm
            g_afm = type(g_afm)(ref.x0 + T[2] * ref.dx, ref.y0 + T[3] * ref.dy, T[0] * ref.dx, T[1] * ref.dy, g_afm.nx, g_afm.ny)
            S.update({k: round(v, 3) for k, v in minfo.items()})
            S["afm_fov_metadata_um"] = round(g_meta.width, 1)
            _log(f"match registration on {reg['target']}: NCC {minfo['match_ncc']:.2f}, prominence {minfo['match_prominence']:.1f}, "
                 f"AFM width {g_afm.width:.1f} um (metadata said {g_meta.width:.1f})")
        else:
            T = C.stage_transform(g_afm, ref)
        afm_on_ref = C.to_grid(afm_lv, T, ref_img.shape)
        S.update(registration=reg["method"], afm_overlap_pct=round(np.isfinite(afm_on_ref).mean() * 100, 1))
        afm_f = afm_lv.copy()
        if crop: afm_f[:crop] = afm_f[crop]
        maps = C.feature_maps(afm_f, g_afm, P["smooth_px"], P["std_win_px"], P["ent_radius_px"])
        min_px = P["min_region_px"] or int(np.ceil(P["min_region_um2"] / (g_afm.dx * g_afm.dy)))
        feats, _ = C.detect(maps, g_afm, noise_um, P["thresh_z"], min_px, crop)
        S.update(afm_fov_um=round(g_afm.width, 1), afm_px_nm=round(g_afm.dx * 1e3, 1), crop_rows=crop, noise_nm=round(noise_um * 1e3, 2),
                 n_features=len(feats), top_feature_relief_nm=round(feats.value.iloc[0] * 1e3, 1) if len(feats) else np.nan)
        _log(f"AFM: {g_afm.width:.1f} um, crop {crop} rows, noise {noise_um*1e3:.1f} nm ({S['noise_method']}), {len(feats)} features")
        R.level_fig(afm_full, bg, afm_lv, od / "01_level.png"); R.maps_fig(maps, crop, od / "02_feature_maps.png")

        xs, ys = zip(*[C.px_to_ref_um(T, ref, r.row_px, r.col_px) for r in feats.itertuples()]) if len(feats) else ((), ())
        feats["x_sem_um"], feats["y_sem_um"] = list(xs), list(ys)
        feats.drop(columns=["row_px", "col_px"]).to_csv(od / "features.csv", index=False)

    # ---- height reference (BSD height or a coarser AFM scan)
    href = None; reg_maps = {}; base_name = "registration"
    if cfg.get("height_ref") is not None:
        h = cfg["height_ref"]
        a, g, _ = load(base / h["path"], to_um=h.get("to_um", False))
        if h.get("level"): a = C.level(a, 1, 2.5)[0]
        href = a if same_grid(g, ref) else C.to_grid(a, C.stage_transform(g, ref), ref_img.shape)
    if afm_on_ref is not None:
        # independent registration check against SEM-side channels (+ optional correction by the consensus offset)
        excl = cfg["registration"].get("check_exclude_prefix")
        chk_ch = {"SEM SE": ref_img}
        if href is not None: chk_ch[cfg["height_ref"]["label"]] = href
        for ch in cfg.get("material", []):
            if not ch.get("same_scan_as_afm"): chk_ch[ch["name"]] = raw_maps[ch["name"]]
        chk = C.registration_check(afm_on_ref, chk_ch, ref)
        if len(chk):
            roles = registration_evidence_provenance(cfg)["channels"]
            chk["evidence_role"] = chk.channel.map(
                lambda name: roles.get(name, {}).get("role", "UNDECLARED")
            )
            chk["corroboration_eligible"] = chk.channel.map(
                lambda name: roles.get(name, {}).get("corroboration_eligible", False)
            )
            chk.to_csv(od / "registration_check.csv", index=False)
            chk = chk[chk.corroboration_eligible].copy()
        S["registration_policy"] = C.REGISTRATION_POLICY
        S["registration_flag"], S["registration_detail"] = C.registration_flag(chk, exclude_prefix=excl)
        off = C.consensus_offset(chk, exclude_prefix=excl)
        saved_map = afm_on_ref
        if off is not None and np.hypot(off[0], off[1]) > 1.0:
            S["check_offset_um"] = f"{off[0]:.2f}, {off[1]:.2f} (from {', '.join(off[2])})"
            T_off = (T[0], T[1], T[2] + off[0] / ref.dx, T[3] + off[1] / ref.dy)
            shifted = C.to_grid(afm_lv, T_off, ref_img.shape)
            reg_maps["saved + check offset (not applied)"] = shifted
        _log(f"registration check: {S['registration_flag']} - {S['registration_detail']}"
             + (f" | consensus offset {S['check_offset_um']} um, reported only" if 'check_offset_um' in S else ""))
        reg_maps = {base_name: afm_on_ref, **reg_maps}
        if href is not None:
            s_px = P["compare_res_um"] / ref.dx / 2
            g_href = C.grad_img(href, s_px)
            try:
                moved, shift = C.ecc_refine(afm_on_ref, g_href, s_px, ref)
                reg_maps["registration + ECC"] = moved; S["ecc_shift_um"] = f"{shift[0]:.2f}, {shift[1]:.2f}"
            except ImportError:
                S["ecc_shift_um"] = "opencv not installed"
                _log("WARNING: opencv not installed - ECC refinement skipped (pip install opencv-python-headless)")
            except Exception as e:
                # Only swallow the expected failure: OpenCV not converging / degenerate input. Anything else is a bug.
                if type(e).__module__.split(".")[0] != "cv2" and not isinstance(e, (ValueError, FloatingPointError)):
                    raise
                S["ecc_shift_um"] = f"failed: {type(e).__name__}"
                _log(f"WARNING: ECC refinement failed ({type(e).__name__}: {str(e).strip().splitlines()[-1][:120]}); "
                     "registration comparison uses the un-refined maps")
            rows = {}
            for k, m in reg_maps.items():
                rows[k], a_, b_ = C.relief_stats(m, href, ref, P["compare_res_um"], s_px, g_href)
                if k == base_name: diff_a, diff_b = a_, b_
            rt_ = pd.DataFrame(rows).T; rt_.to_csv(od / "registration_comparison.csv")
            S.update(height_ref=cfg["height_ref"]["label"], r_vs_ref=round(rt_.loc[base_name, "pearson_r"], 3),
                     rmse_vs_ref_nm=round(rt_.loc[base_name, "rmse_nm"], 1), gain_afm_per_ref=round(rt_.loc[base_name, "gain"], 3),
                     r_range=f"{rt_.pearson_r.min():.2f} to {rt_.pearson_r.max():.2f}")
            _log(f"AFM vs {cfg['height_ref']['label']}: r {S['r_vs_ref']}, RMSE {S['rmse_vs_ref_nm']} nm (r range {S['r_range']})")
            R.difference_fig(diff_a, diff_b, cfg["height_ref"]["label"], ref, od / "04_afm_minus_reference.png")
        if P["refine_ecc"] and "registration + ECC" in reg_maps:
            _log("ECC refinement retained as a diagnostic only")
        R.alignment_fig(ref_img, ref, afm_on_ref, href, (cfg.get("height_ref") or {}).get("label", ""), od / "03_alignment.png")

    provenance = registration_evidence_provenance(cfg)
    provenance["registration_policy"] = C.REGISTRATION_POLICY

    S["registration_fit_channels"] = ", ".join(provenance["fit_channels"])
    S["fit_provenance_known"] = provenance["fit_provenance_known"]
    S["independent_registration_validated"] = False

    (od / "registration_provenance.json").write_text(
        json.dumps(provenance, indent=2)
    )

    # ---- material channels: z-maps on the reference grid
    zmaps = {ch["name"]: C.material_z(raw_maps[ch["name"]], ref, ch, P) for ch in cfg.get("material", [])}
    channels = cfg.get("material", [])

    # ---- decision table + stability
    cand = C.candidates(feats, zmaps, channels, ref, P, T)
    dec = C.decision_table(cand, afm_on_ref, zmaps, channels, ref, noise_um or 1.0, P)
    if len(dec):
        dec, n_runs = C.stability(cand, reg_maps or {base_name: None}, base_name, zmaps, channels, ref, noise_um or 1.0, P, dec)
        S.update(n_candidates=len(dec), stability_runs=n_runs, n_stable=int((dec.stability >= 0.8).sum()), n_uncertain=int((dec.stability < 0.6).sum()))
        for k, v in dec.conclusion.value_counts().items(): S[f"n_{k.replace(' ', '_').replace(',', '').replace('/', '_')}"] = int(v)
        top_frac = dec.conclusion.value_counts(normalize=True).iloc[0]
        if afm_on_ref is None:
            # survey mode: without AFM every candidate is 'not enough data -> AFM scan there' by design
            S["decision_flag"] = f"survey mode: {len(dec)} ranked AFM scan targets"
        else:
            S["decision_flag"] = (f"dominated by '{dec.conclusion.value_counts().index[0]}' ({top_frac:.0%}): thresholds need tuning for this sample"
                                  if top_frac > 0.7 and len(dec) >= 10 else "ok")
        _log("decision: " + ", ".join(f"{k} {v}" for k, v in dec.conclusion.value_counts().items()) + f" | stable {S['n_stable']}/{len(dec)} over {n_runs} runs")

    # ---- BSD quadrant geometry
    if cfg.get("quadrants") and afm_on_ref is not None and not fast:
        quads = {k: load(base / p)[0] for k, p in cfg["quadrants"].items()}
        h_bsd, refh, okb, folds, pkg = C.bsd_geometry(quads, afm_on_ref, href, ref, P)
        dec["bsd_relief_nm"] = [C.disk_relief(h_bsd, ref, r.x_sem_um, r.y_sem_um, r.radius_um) for r in dec.itertuples()]
        kn = dec[dec.relief_flag.astype(str).isin(["0", "1"]) & dec.bsd_relief_nm.notna()]
        m1 = kn[kn.relief_flag.astype(str) == "1"].bsd_relief_nm.median(); m0 = kn[kn.relief_flag.astype(str) == "0"].bsd_relief_nm.median()
        nd = dec.conclusion == "not enough data"; dec["provisional_from_bsd"] = ""
        if np.isfinite(m1) and np.isfinite(m0) and m1 > 1.5 * m0:
            cut = (m1 + m0) / 2
            dec.loc[nd, "provisional_from_bsd"] = np.where(dec.loc[nd, "bsd_relief_nm"] > cut, "likely relief -> likely mixed", "likely flat -> likely composition")
        else:
            dec.loc[nd, "provisional_from_bsd"] = "unclear: BSD relief does not separate AFM relief from flat"
        S.update(bsd_geom_heldout_r=" / ".join(f"{f[0]:.2f}" for f in folds), bsd_geom_gain_spread=round(max(f[2] for f in folds) / min(f[2] for f in folds), 1),
                 bsd_ref_r_same_filter=round(pkg[0], 2))
        _log(f"BSD geometry: held-out r {S['bsd_geom_heldout_r']}, gain spread {S['bsd_geom_gain_spread']}x")
        R.bsd_geometry_fig(h_bsd, refh, okb, ref, afm_on_ref, dec[nd], S["bsd_geom_heldout_r"], od / "07_bsd_geometry.png")
    if len(dec):
        dec["registration_fit_channels"] = S["registration_fit_channels"]
        dec["registration_fit_provenance_known"] = S["fit_provenance_known"]
        dec["independent_registration_validated"] = False
        dec["registration_evidence_roles"] = json.dumps(provenance["channels"])
        dec.to_csv(od / "decision_table.csv", index=False)
        R.decision_fig(ref_img, ref, afm_on_ref, dec, f"{name}: conclusion per candidate (numbers = rank)", od / "05_decision_map.png")

    # ---- information map, top-feature profile, landmarks, exports
    if afm_lv is not None:
        tiles, H0, w = C.entropy_tiles(afm_lv, noise_img, noise_um, g_afm, crop, T, ref, P)
        tiles.to_csv(od / "entropy_tiles.csv", index=False)
        S.update(n_tiles=len(tiles), tiles_over_1bit=int((tiles.excess_bits > 1).sum()), max_excess_bits=round(tiles.excess_bits.max(), 2))
        R.tiles_fig(afm_lv, tiles, crop, P["tile_px"], od / "06_entropy_tiles.png")
        if len(feats):
            _, bg_full = C.level(afm, P["level_order"], P["level_clip"])
            z_full = afm_full - bg_full; z_full -= np.nanmedian(z_full[crop:])
            f1 = feats.iloc[0]
            info, across, along = C.feature_profile(afm_lv, g_afm, (f1.y_um - g_afm.y0) / g_afm.dy, (f1.x_um - g_afm.x0) / g_afm.dx, f1.area_um2, z_sample=z_full)
            S.update(top_feature_kind=info["kind"], top_feature_amplitude_nm=round(info["amplitude_nm"], 0), top_feature_width_um=round(info["width_half_um"], 2))
            R.profile_fig(z_full, crop, info, across, along, od / "08_top_feature_profile.png")
        if href is not None and not fast:
            ex = (feats.iloc[0].x_sem_um, feats.iloc[0].y_sem_um) if len(feats) else None
            lm, good, summ, verdict = C.landmarks(reg_maps, "registration", href, ref, ex, P)
            lm.to_csv(od / "registration_landmarks.csv", index=False)
            summ.to_csv(od / "registration_landmark_summary.csv")
            S["landmark_verdict"] = verdict
            _log(f"landmarks: {verdict}")
            R.landmarks_fig(ref_img, ref, reg_maps["registration"], good, od / "09_registration_landmarks.png")
        ex_dir = od / "exports"; ex_dir.mkdir(exist_ok=True)
        np.save(ex_dir / "afm_levelled_um.npy", afm_lv.astype(np.float32)); Image.fromarray(afm_lv.astype(np.float32)).save(ex_dir / "afm_levelled_um.tif")
        np.save(ex_dir / "afm_on_ref_grid_um.npy", afm_on_ref.astype(np.float32)); np.save(ex_dir / "afm_valid_mask_on_ref.npy", np.isfinite(afm_on_ref))
        (ex_dir / "registration.json").write_text(json.dumps(dict(provenance=provenance, field=name, units="um", method=cfg["registration"]["method"], final=base_name,
            transform=dict(formula="ref_px = scale * afm_px + translation", scale_xy=[float(T[0]), float(T[1])], translation_xy=[float(T[2]), float(T[3])]),
            afm_grid=g_afm.as_dict(), ref_grid=ref.as_dict(), crop_top_rows=int(crop), noise_um=float(noise_um)), indent=1))
    S["runtime_s"] = round(time.time() - t0, 1)
    return S
