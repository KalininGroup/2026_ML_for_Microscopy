"""PS/LDPE polymer: FIRE calibration audit, force-curve physics and relative nanomechanics.

    python run_polymer_mech.py      (~3-5 min)

Outputs -> results/polymer_mech/
    calibration_availability.csv / .json    what is stored, its status and source
    force_curves.csv                        calibration-free curve parameters (mV, µm)
    hypothetical_modulus_bracket.csv        Hertz/DMT moduli under LABELLED hypothetical calibrations
    domains.csv                             per-domain relative mechanics (BSD-defined domains)
    mech_summary.json                       every number quoted in the report
    P01..P08 figures (300 dpi)

Design rules
* The native file is opened read-only.  No calibration constant is invented; stored nominal
  values are labelled 'nominal', values derived from physics bounds 'bound', and everything
  else 'hypothetical'.
* Domains are defined from BSD only; FIRE is registered to the SEM on its *topography*
  channel (not on stiffness), so domain/matrix contrast is not circular.
* Inference is at domain level (bootstrap over domains); up-sampled pixels are never counted
  as independent measurements.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology

sys.path.insert(0, str(Path(__file__).parent))
from fsw import afm, bsd, features, io, mech as M, registration as R, stats  # noqa: E402
from fsw.plotting import dump_json, plt, save  # noqa: E402

OUT = Path(__file__).parent / "results" / "polymer_mech"
OUT.mkdir(parents=True, exist_ok=True)
NATIVE = Path(io.DATA_ROOT) / "native" / "Hackathon 7.0.fsexp"
RNG = np.random.default_rng(20261217)
DPI = 300
T0 = time.time()
J: dict = {"native_file": "native/" + NATIVE.name, "random_seed": 20261217}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5})


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def boot_ci(x, fn=np.median, n=4000, q=(2.5, 97.5)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return [np.nan, np.nan]
    b = np.array([fn(RNG.choice(x, len(x))) for _ in range(n)])
    return np.percentile(b, q).tolist()


# =================================================================== 0. audit: native file + exported metadata
f = M.open_fsexp(NATIVE)
regions = M.region_table(f)
J["native_regions"] = regions
fire_groups = {r["region"]: r["group"].rsplit("/", 1)[0] for r in regions if r["channel"] == "AFM Stiffness"}
log("FIRE regions in native file", list(fire_groups))
G_FINE = fire_groups["Region 4 FIRE"]
G_BROAD = fire_groups["Region 3 AFM"]


def grp(base, ch):
    return [g for g in f[base] if g.endswith(f"_Channel_{ch}")][0]


fi = M.frame_meta(f, f"{G_FINE}/{grp(G_FINE, 10)}")
m0 = fi["meta_data_raw_0"]
curves = M.read_curves(f)
cmeta = curves[0]["meta"]
meta_dir = Path(io.DATA_ROOT) / "polymer" / "data" / "Polymer" / "metadata"
exp_meta = json.loads((meta_dir / "experiment_metadata.json").read_text(encoding="utf-8"))
reg_meta = json.loads((meta_dir / "registration_and_limitations.json").read_text(encoding="utf-8"))
exp_txt = json.dumps(exp_meta) + json.dumps(reg_meta)


def find_note():
    for k in ("calibration_note", "calibration_notes", "limitations"):
        for dct in (exp_meta, reg_meta):
            if k in dct:
                return dct[k]
    return None


CAL = [
    # quantity, value, unit, status, source, consequence
    ("Cantilever spring constant k", m0.get("afm_tip_spring_constant"), "N/m", "nominal (manufacturer); not calibrated",
     "FRAME_INFO afm_tip_spring_constant; curve metadata tipSpringConstant=11850 mN/m", "all forces scale with k"),
    ("Deflection sensitivity S", m0.get("afm_tipSensitivity"), "nm/mV", "flagged 'Calibrated: false'; physically too large (see bound)",
     "FRAME_INFO afm_tipSensitivity; curve metadata tipDeflectionSensitivity", "forces scale with S; contact stiffness diverges as S -> S_max"),
    ("Amplitude (FIRE excitation) sensitivity", None, "-", "missing", "not stored", "FIRE stiffness cannot be converted to force units independently"),
    ("Tip radius R", m0.get("afm_tip_radius"), "-", "nominal (new tip, manufacturer); no tip characterisation", "FRAME_INFO afm_tip_radius",
     "Hertz E ~ R^-1/2; DMT a ~ R^1/2"),
    ("Tip half-angle", m0.get("afm_tip_half_angle"), "deg", "nominal", "FRAME_INFO afm_tip_half_angle", "cone vs sphere model choice"),
    ("Tip modulus / Poisson", f"{cmeta.get('tipYoungs_GPa')} GPa / {cmeta.get('tipPoisson')}", "-", "nominal (Si)", "curve metadata", "negligible for polymers"),
    ("Resonance frequency f0", m0.get("afm_tipResonanceFrequency"), "kHz", "measured by the instrument (only 'calibrated' probe property)",
     "FRAME_INFO afm_tipResonanceFrequency", "input to Sader / beam-theory k estimates"),
    ("Quality factor Q", m0.get("afm_tip_q_factor_in_air"), "-", "nominal value 'in air'; FusionScope operates in vacuum; not measured",
     "FRAME_INFO afm_tip_q_factor_in_air", "Sader k cannot be evaluated reliably"),
    ("Cantilever L x w x t", f"{m0.get('afm_tip_cantilever_length')} x {m0.get('afm_tip_cantilever_width')} x {m0.get('afm_tip_cantilever_thickness')}",
     "-", "nominal; piezoresistive cantilever with heater, not a plain rectangle", "FRAME_INFO", "beam-theory k is approximate"),
    ("FIRE setpoint", f"{m0.get('afm_setpoint'):.2f}", m0.get("afm_setpoint_units"), "stored; meaning (deflection vs amplitude) not documented",
     "FRAME_INFO afm_setpoint", "peak force unknown -> Hertz load unknown"),
    ("FIRE excitation", f"{m0.get('afm_excitationFrequency')} kHz, {m0.get('afm_excitationAmplitude'):.2f} (units not stored, likely µm)", "-",
     "stored", "FRAME_INFO afm_excitationFrequency/Amplitude", "sets strain rate (~kHz) for viscoelastic interpretation"),
    ("Peak force / load in FIRE", None, "nN", "missing", "not stored", "required for any contact-mechanics inversion"),
    ("Z calibration", "zSensor = " + str(cmeta.get("zSensor")), "-", "closed-loop Z sensor used; sensor calibration not stated",
     "curve metadata zSensor, zResolution_nm=0.1", "Z error multiplies the S bound"),
    ("Contact point / indentation in FIRE", None, "-", "missing", "not stored", "indentation unknown"),
    ("Adhesion channel", "nN", "nN", "derived from nominal k and S (verified below: F = k*S*dV)", "curve fields Adhesion; FIRE channel 11",
     "absolute adhesion inherits k and S errors (S over-states >= 23 %)"),
    ("Force curves", len(curves), "curves", "PRESENT in the native .fsexp (absent from the exported package)", "SpectralData/AFM/*_Curve/RawPairs_FD",
     "allow a physical bound on S and calibration-free slope ratios"),
    ("Line rate / pixels / speed", f"{m0.get('afm_lineFrequency')} Hz, 500x500, {m0.get('afm_surfaceSpeed'):.1f} µm/s", "-", "stored",
     "FRAME_INFO", "trace/retrace lag analysis"),
    ("FIRE algorithm", "Finite Impulse Response Excitation (off-resonance)", "-", "described qualitatively by QD; equations not published",
     "fusionscope.com/correlative_microscopy/measurements.html; Jangid 2024 MSc thesis", "stiffness is an instrument output (N/m), not a modulus"),
    ("FIRE processing pipeline", " -> ".join(c for c in regions[[r['group'] for r in regions].index(f'{G_FINE}/{grp(G_FINE, 10)}')]["pipeline"]),
     "-", "Raw layers are pre-pipeline (used here)", "FRAME_INFO pipeline_string", "display rescale/auto-adjust do not touch Raw"),
    ("Reference samples", None, "-", "missing (no sapphire/Si for S, no reference polymer)", "-", "no route to absolute modulus"),
    ("Environment (T, RH, vacuum)", None, "-", "not stored for AFM; SEM chamber implies vacuum", "-", "polymer moduli are T/rate dependent"),
    ("Dataset calibration note", find_note(), "-", "provider statement", "metadata json", "provider states values are not validated ground truth"),
]
cal_rows = [dict(zip(["quantity", "value", "unit", "status", "source", "consequence"], [str(v) if v is not None else "" for v in r])) for r in CAL]
with open(OUT / "calibration_availability.csv", "w", newline="", encoding="utf-8") as f_:
    w_ = csv.DictWriter(f_, fieldnames=list(cal_rows[0])); w_.writeheader(); w_.writerows(cal_rows)
J["calibration_availability"] = cal_rows

# =================================================================== 1. force curves (calibration-free) and physics bounds
K_NOM, S_NOM = 11.85, float(cmeta["tipDeflectionSensitivity"])
cur = []
for c in curves:
    a = M.analyse_curve(c)
    a.update({"id": c["id"], "x_um": c["pos_xy_um"][0], "y_um": c["pos_xy_um"][1], "timestamp": c["timestamp"],
              "stored_adhesion_nN": c["stored"]["Adhesion"], "stored_fit_slope": c["stored"]["FitSlope"],
              "adhesion_reconstructed_nN (k_nom*S_nom*pull-off)": M.force_nN(a["pull_off_mV"], K_NOM, S_NOM),
              "trigger_mV": c["meta"]["trigger"]})
    cur.append(a)
ff = io.load_polymer()["fine"]["fire_frame"]
fine_x = (ff.x0, ff.x0 + ff.px * ff.shape[1]); fine_y = (ff.y0, ff.y0 + ff.py * ff.shape[0])
fi_b = M.frame_meta(f, f"{G_BROAD}/{grp(G_BROAD, 10)}")
fire_t0 = int(float(fi["meta_data_raw_0"]["timeStamp"]))
for a in cur:
    a["field"] = "fine FIRE field" if (fine_x[0] <= a["x_um"] <= fine_x[1] and fine_y[0] <= a["y_um"] <= fine_y[1]) else "broad field"
    a["phase_of_session"] = ("before FIRE scan" if a["timestamp"] < fire_t0 else "after SEM/EDS exposure") if a["field"] == "fine FIRE field" else "broad field"
recon_err = [abs(a["adhesion_reconstructed_nN (k_nom*S_nom*pull-off)"] / a["stored_adhesion_nN"] - 1) for a in cur if a["noise_mV"] < 0.02]
slopes = np.array([a["slope_app_mV_per_um"] for a in cur])
slopes_r = np.array([a["slope_ret_mV_per_um"] for a in cur])
S_MAX = M.sensitivity_upper_bound(np.nanmax(slopes))
S_MAX_RET = M.sensitivity_upper_bound(np.nanmax(slopes_r))
J["force_curves"] = {
    "n": len(cur), "layout": "4096 samples: 3072 approach (y1) + 1024 retract (y2); x = Z sensor (µm); deflection in mV",
    "adhesion_formula_verified": f"stored Adhesion = k_nom * S_nom * pull-off(mV): median |rel. error| {np.median(recon_err):.3%} on {len(recon_err)} low-noise curves",
    "S_upper_bound_nm_per_mV (approach, steepest curve)": S_MAX,
    "S_upper_bound_nm_per_mV (retract, steepest curve)": S_MAX_RET,
    "stored_S_nm_per_mV": S_NOM, "stored_S_overstates_by_at_least": S_NOM / S_MAX - 1,
    "bound_logic": "on any sample the cantilever deflection change cannot exceed the Z travel (dDefl/dZ <= 1); slope 84.8 mV/µm "
                   "x 14.55 nm/mV = 1.23 > 1 is impossible, so S*Zcal <= 1000/84.8 nm/mV.  The bound becomes an equality only "
                   "on an infinitely stiff sample; on PS it is strict, so the true S is lower still.",
}
with open(OUT / "force_curves.csv", "w", newline="", encoding="utf-8") as f_:
    w_ = csv.DictWriter(f_, fieldnames=list(cur[0])); w_.writeheader(); w_.writerows(cur)
log("curves", [(a["id"], round(a["slope_app_mV_per_um"], 1), round(a["pull_off_mV"], 3), a["phase_of_session"]) for a in cur])
log("S bound", S_MAX, S_MAX_RET, "adhesion recon err", np.median(recon_err))

# beam-theory / Sader estimates of k: hypothetical, shown only to quantify the spread
f0 = float(m0["afm_tipResonanceFrequency"]) * 1e3
k_eb, t_eb = M.euler_bernoulli_k(f0, 300e-6, 100e-6)
k_sader = M.sader_k(f0, float(m0["afm_tip_q_factor_in_air"]), 300e-6, 100e-6)
J["spring_constant_estimates_hypothetical"] = {
    "nominal_stored": K_NOM, "euler_bernoulli_from_f0_and_nominal_L_w (rectangular Si)": float(k_eb), "implied_thickness_um": float(t_eb * 1e6),
    "sader_with_nominal_Q_in_air": float(k_sader),
    "status": "HYPOTHETICAL: piezoresistive lever is not a plain rectangle; Q is a nominal 'in air' value, the instrument runs in vacuum",
    "spread_factor": float(max(k_eb, k_sader, K_NOM) / min(k_eb, k_sader, K_NOM))}

# hypothetical bracket: modulus of the matrix-like and domain-like curves under labelled calibrations
mat_c = [a for a in cur if a["field"] == "fine FIRE field" and a["slope_app_mV_per_um"] > 60]
dom_c = [a for a in cur if a["field"] == "fine FIRE field" and a["slope_app_mV_per_um"] < 40]
s_mat = float(np.median([a["slope_app_mV_per_um"] for a in mat_c]))
s_dom = float(np.median([a["slope_app_mV_per_um"] for a in dom_c]))
J["force_curves"]["slope_ratio_soft_over_stiff (calibration-free)"] = s_dom / s_mat
J["force_curves"]["n_soft_curves"] = len(dom_c); J["force_curves"]["n_stiff_curves"] = len(mat_c)
br = []
for S_frac in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
    S_h = S_frac * S_MAX
    for k_h in (6.0, K_NOM, 20.0):
        for R_h in (5.0, 10.0, 20.0, 40.0):
            for lab, s_, adh_mv in (("stiff (matrix-like) curves", s_mat, np.median([a["pull_off_mV"] for a in mat_c if a["phase_of_session"] == "before FIRE scan"])),
                                    ("soft (domain-like) curves", s_dom, np.median([a["pull_off_mV"] for a in dom_c]))):
                ks = float(M.sample_stiffness(s_, k_h, S_h))
                F_ = M.force_nN(1.0, k_h, S_h)                       # trigger 1 mV above baseline
                Fa = M.force_nN(adh_mv, k_h, S_h)
                E_h, a_h = M.hertz_dmt_modulus(ks, F_, R_h, 0.0)
                E_d, a_d = M.hertz_dmt_modulus(ks, F_, R_h, Fa)
                br.append({"curve_group": lab, "S_nm_per_mV": S_h, "S_over_bound": S_frac, "k_N_per_m": k_h, "R_nm": R_h,
                           "contact_stiffness_N_per_m": ks, "load_at_trigger_nN": F_, "adhesion_nN": Fa,
                           "E_hertz_GPa": float(E_h), "E_dmt_GPa": float(E_d), "contact_radius_dmt_nm": float(a_d),
                           "tabor_mu": float(M.tabor_parameter(Fa, R_h, max(float(E_d) / (1 - 0.35 ** 2), 1e-3))) if np.isfinite(E_d) else np.nan,
                           "status": "HYPOTHETICAL calibration"})
with open(OUT / "hypothetical_modulus_bracket.csv", "w", newline="", encoding="utf-8") as f_:
    w_ = csv.DictWriter(f_, fieldnames=list(br[0])); w_.writeheader(); w_.writerows(br)
for lab in ("stiff (matrix-like) curves", "soft (domain-like) curves"):
    e_ = np.array([b["E_dmt_GPa"] for b in br if b["curve_group"] == lab])
    J["force_curves"][f"hypothetical_E_dmt_range_GPa {lab}"] = [float(np.nanmin(e_)), float(np.nanmax(e_))]
    J["force_curves"][f"hypothetical_E_dmt_span_orders_of_magnitude {lab}"] = float(np.log10(np.nanmax(e_) / np.nanmin(e_)))
mu_ = np.array([b["tabor_mu"] for b in br])
J["force_curves"]["tabor_mu_range"] = [float(np.nanmin(mu_)), float(np.nanmax(mu_))]
log("bracket", {k: v for k, v in J["force_curves"].items() if "hypothetical" in k or "tabor" in k})

# =================================================================== 2. FIRE maps: native raw vs exported; artefacts
P = io.load_polymer()
F = P["fine"]
raw = {}
for ch, nm in ((0, "topo"), (1, "error"), (4, "deflection"), (10, "stiffness"), (11, "adhesion")):
    for dr, dn in ((0, "trace"), (1, "retrace")):
        raw[f"{nm}_{dn}"] = M.read_layer(f, f"{G_FINE}/{grp(G_FINE, ch)}", dr)
same = {k: float(np.nanmax(np.abs(raw[f"{k}_trace"] - F[f"fire_{k}_trace"])) / np.nanmax(np.abs(raw[f"{k}_trace"])))
        for k in ("stiffness", "adhesion")}
art = {}
for k in ("stiffness_trace", "stiffness_retrace", "adhesion_trace", "adhesion_retrace"):
    a = raw[k]
    v = a[np.isfinite(a)]
    art[k] = {"min": float(v.min()), "max": float(v.max()), "median": float(np.median(v)), "frac_nonpositive": float(np.mean(v <= 0)),
              "frac_at_max": float(np.mean(v == v.max())), "frac_at_min": float(np.mean(v == v.min())),
              "p1": float(np.percentile(v, 1)), "p99": float(np.percentile(v, 99))}
# trace/retrace lag along the fast axis (pixels), from row-wise cross-correlation of log stiffness
lt, lr = np.log(np.clip(raw["stiffness_trace"], 1, None)), np.log(np.clip(raw["stiffness_retrace"], 1, None))
lags = np.arange(-8, 9)
cc_ = [np.nanmean([np.corrcoef(np.roll(lt[i], l)[10:-10], lr[i][10:-10])[0, 1] for i in range(0, 500, 5)]) for l in lags]
lag_px = int(lags[int(np.argmax(cc_))])
J["fire_maps"] = {"raw_equals_exported_max_rel_diff": same, "artefact_screen": art,
                  "trace_retrace_lag_px (fast axis)": lag_px, "trace_retrace_lag_um": lag_px * ff.px,
                  "trace_retrace_peak_corr": float(np.max(cc_)),
                  "stiffness_units": "nN/µm (= mN/m); instrument output, NOT a modulus"}
log("FIRE raw vs exported", same, "lag", lag_px, "corr", max(cc_))

# =================================================================== 3. registration on TOPOGRAPHY and BSD-defined domains
sf, af = F["sem_frame"], F["afm_frame"]
SH = sf.shape
p_ = sf.px
dec = bsd.decompose(F["bsd"])
S_ = dec["S"]; vb = dec["valid"]
fixS = np.where(vb, S_, np.nanmedian(S_))
hsaved = np.where(vb, F["bsd_height_saved"], np.nanmedian(F["bsd_height_saved"][vb]))
scale = (sf.px / ff.px, sf.py / ff.py)
regs = {}
for dn in ("trace", "retrace"):
    topo = afm.line_level(raw[f"topo_{dn}"])
    regs[dn] = R.register(R.highpass(hsaved, 6), vb, R.highpass(topo, 3), scale, moving_px_um=(ff.px, ff.py),
                          tile=120, step=60, search=30, min_ncc=0.1)
reg_st = R.register(R.highpass(fixS, 6), vb, R.highpass(np.log(np.clip(raw["stiffness_trace"], 1, None)), 3), scale,
                    moving_px_um=(ff.px, ff.py), tile=120, step=60, search=30, min_ncc=0.1)
rr_, cc_g = np.mgrid[0:SH[0]:40, 0:SH[1]:40]
m_topo = np.array(regs["trace"].model(cc_g.ravel(), rr_.ravel()))
m_st = np.array(reg_st.model(cc_g.ravel(), rr_.ravel()))
ins = (m_topo[0] > 0) & (m_topo[0] < 500) & (m_topo[1] > 0) & (m_topo[1] < 500)
J["registration"] = {"FIRE_topography_to_BSD_height": {k: v for k, v in regs["trace"].loo.items()},
                     "FIRE_topography_retrace": {k: v for k, v in regs["retrace"].loo.items()},
                     "topography_vs_previous_stiffness_registration_median_um": float(np.median(np.hypot((m_topo[0] - m_st[0]) * ff.px, (m_topo[1] - m_st[1]) * ff.py)[ins])),
                     "n_control_points": len(regs["trace"].control_points)}
log("registration", J["registration"])
W = {}
for dn in ("trace", "retrace"):
    for k in ("stiffness", "adhesion", "topo", "error"):
        a = raw[f"{k}_{dn}"]
        if k == "stiffness":
            a = np.log(np.clip(a, 1, None))
        if k == "topo":
            a = afm.line_level(a) * 1000.0                       # nm
        W[f"{k}_{dn}"] = R.warp_to_fixed(a, regs[dn].model, SH)
in_fire = np.isfinite(W["stiffness_trace"]) & np.isfinite(W["stiffness_retrace"])
Hn = np.where(in_fire, W["topo_trace"], np.nan)
_mk = np.isfinite(Hn).astype(float)                   # masked (normalised) Gaussian: no bias at the FIRE-field border


def mgauss(a, sig):
    return ndi.gaussian_filter(np.nan_to_num(a), sig) / np.maximum(ndi.gaussian_filter(_mk, sig), 1e-6)


Hs = mgauss(Hn, 1.0)
gy, gx = np.gradient(Hs, p_ * 1000, p_ * 1000)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
curv = ndi.laplace(mgauss(Hn, 3.0)) / (p_ * 1000) ** 2 * 1e3  # 1/µm (approx)
hp = Hn - mgauss(Hn, 2.0 / p_)


def segment(zthr=-2.0, min_px=25):
    Ssm = ndi.gaussian_filter(fixS, 1.5)
    bg = ndi.gaussian_filter(fixS, 40)
    Z = features.robust_z(Ssm - bg, vb)
    thr_dark = -filters.threshold_otsu(np.clip(-Z[vb], 0, None))
    dark = (Z < min(thr_dark, zthr)) & vb
    return morphology.remove_small_objects(ndi.binary_opening(dark, iterations=1), min_px), Z


dark, Zb = segment()
valid_all = vb & in_fire


def domain_table(dark_mask, erode=2, inner=4, outer=12, shift=(0, 0)):
    """Per-domain contrasts (domain interior vs matrix ring that excludes other domains)."""
    lab = measure.label(dark_mask)
    others = ndi.binary_dilation(dark_mask, iterations=inner)
    rows = []
    sh = lambda a: np.roll(np.roll(a, shift[0], 0), shift[1], 1) if shift != (0, 0) else a  # noqa: E731
    Wt, Wr, At, Ar, Et = (sh(W["stiffness_trace"]), sh(W["stiffness_retrace"]), sh(W["adhesion_trace"]), sh(W["adhesion_retrace"]), sh(W["error_trace"]))
    for q in measure.regionprops(lab):
        m = lab == q.label
        if not (in_fire[m].mean() > 0.95) or m.sum() < 40:
            continue
        mi = ndi.binary_erosion(m, iterations=erode) if erode else m
        if mi.sum() < 10:
            continue
        ring = stats.ring_of(m, inner, outer, valid_all) & ~others
        if ring.sum() < 50:
            continue
        r0, c0 = q.centroid
        x_, y_ = sf.to_world(c0, r0)
        rows.append({"label": int(q.label), "x_um": float(x_), "y_um": float(y_), "eq_diam_um": float(q.equivalent_diameter_area * p_),
                     "area_um2": float(m.sum() * p_ * p_), "bsd_z": float(np.mean(Zb[m])),
                     "dlogS_trace": float(np.nanmedian(Wt[mi]) - np.nanmedian(Wt[ring])),
                     "dlogS_retrace": float(np.nanmedian(Wr[mi]) - np.nanmedian(Wr[ring])),
                     "adh_ratio_trace": float(np.nanmedian(At[mi]) / np.nanmedian(At[ring])),
                     "adh_ratio_retrace": float(np.nanmedian(Ar[mi]) / np.nanmedian(Ar[ring])),
                     "dH_nm": float(np.nanmedian(Hn[m]) - np.nanmedian(Hn[ring])),
                     "slope_dom_deg": float(np.nanmedian(slope[mi])), "slope_ring_deg": float(np.nanmedian(slope[ring])),
                     "curv_dom": float(np.nanmedian(curv[mi])), "curv_ring": float(np.nanmedian(curv[ring])),
                     "err_dom": float(np.nanmedian(np.abs(Et[mi]))), "err_ring": float(np.nanmedian(np.abs(Et[ring]))),
                     "matrix_logS": float(np.nanmedian(Wt[ring])), "n_interior_px": int(mi.sum())})
    return rows


dom = domain_table(dark)
D = {k: np.array([r[k] for r in dom]) for k in dom[0]}
with open(OUT / "domains.csv", "w", newline="", encoding="utf-8") as f_:
    w_ = csv.DictWriter(f_, fieldnames=list(dom[0])); w_.writeheader(); w_.writerows(dom)
ratio_t = np.exp(D["dlogS_trace"]); ratio_r = np.exp(D["dlogS_retrace"])
J["domains"] = {
    "n_domains": len(dom), "definition": "BSD dark objects (robust z < min(Otsu, -2), >= 25 px); interior = 2-px erosion; "
                                          "matrix ring 4-12 px outside, excluding other domains",
    "stiffness_ratio_trace_median": float(np.median(ratio_t)), "ci95_bootstrap_domains": boot_ci(ratio_t),
    "stiffness_ratio_retrace_median": float(np.median(ratio_r)), "ci95_retrace": boot_ci(ratio_r),
    "fraction_domains_softer_trace": float(np.mean(ratio_t < 1)),
    "trace_retrace_r_log_ratio": float(np.corrcoef(D["dlogS_trace"], D["dlogS_retrace"])[0, 1]),
    "adhesion_ratio_median": float(np.median(D["adh_ratio_trace"])), "adhesion_ratio_ci95": boot_ci(D["adh_ratio_trace"]),
    "adhesion_ratio_retrace_median": float(np.median(D["adh_ratio_retrace"])),
    "relief_dH_nm_median": float(np.median(D["dH_nm"])), "relief_dH_ci95": boot_ci(D["dH_nm"]),
    "fraction_domains_raised": float(np.mean(D["dH_nm"] > 0)),
    "error_signal_ratio_median": float(np.median(D["err_dom"] / D["err_ring"])),
    "area_fraction_domains_in_fire": float((dark & in_fire).sum() / in_fire.sum()),
}
log("domains", {k: (np.round(v, 3) if isinstance(v, (float, list)) else v) for k, v in J["domains"].items() if k != "definition"})

# =================================================================== 4. topographic controls
# (a) domain-level regression: dlogS ~ 1 + dH + (slope_dom - slope_ring) + (curv_dom - curv_ring) + log(size); intercept = controlled contrast
Xd = np.c_[np.ones(len(dom)), D["dH_nm"] / 10, D["slope_dom_deg"] - D["slope_ring_deg"], D["curv_dom"] - D["curv_ring"],
           np.log(D["eq_diam_um"] / np.median(D["eq_diam_um"]))]
names = ["intercept (controlled log ratio)", "per 10 nm relief", "per deg slope difference", "per unit curvature difference", "per ln size"]
bD = np.linalg.lstsq(Xd, D["dlogS_trace"], rcond=None)[0]
bs = []
for _ in range(4000):
    i_ = RNG.integers(0, len(dom), len(dom))
    bs.append(np.linalg.lstsq(Xd[i_], D["dlogS_trace"][i_], rcond=None)[0])
bs = np.array(bs)
res_ = D["dlogS_trace"] - Xd @ bD
J["topographic_control_domain_level"] = {
    "coefficients": {n: {"est": float(b), "ci95": np.percentile(bs[:, i], [2.5, 97.5]).tolist()} for i, (n, b) in enumerate(zip(names, bD))},
    "controlled_ratio": float(np.exp(bD[0])), "controlled_ratio_ci95": np.exp(np.percentile(bs[:, 0], [2.5, 97.5])).tolist(),
    "R2": float(1 - res_.var() / D["dlogS_trace"].var()),
    "note": "ratio for a domain with zero relief, the same slope/curvature as its ring and median size"}
# (b) pixel-level matching: interior pixels vs matrix pixels in the same slope x curvature x |hp| bins, per domain
lab_d = measure.label(dark)
others = ndi.binary_dilation(dark, iterations=4)
matrix_all = valid_all & ~others
sb = np.digitize(slope, [1, 2, 4, 8]); cb = np.digitize(curv, np.nanpercentile(curv[matrix_all], [20, 40, 60, 80]))
hb = np.digitize(np.abs(np.nan_to_num(hp)), [5, 10, 20])
cell = sb * 100 + cb * 10 + hb
matched = []
for r_ in dom:
    m = ndi.binary_erosion(lab_d == r_["label"], iterations=2)
    loc = np.zeros_like(m)
    cc0, rr0 = sf.to_pix(r_["x_um"], r_["y_um"])
    win = (slice(max(int(rr0) - 100, 0), int(rr0) + 100), slice(max(int(cc0) - 100, 0), int(cc0) + 100))
    loc[win] = True
    mm = matrix_all & loc
    vals = []
    for cval in np.unique(cell[m]):
        a_ = W["stiffness_trace"][m & (cell == cval)]
        b_ = W["stiffness_trace"][mm & (cell == cval)]
        if len(a_) >= 3 and len(b_) >= 10:
            vals.append((len(a_), np.nanmedian(a_) - np.nanmedian(b_)))
    if vals:
        n_, v_ = np.array(vals).T
        matched.append(float(np.sum(n_ * v_) / n_.sum()))
matched = np.array(matched)
J["topographic_control_matched_pixels"] = {"n_domains": int(len(matched)), "matched_ratio_median": float(np.exp(np.median(matched))),
                                           "ci95": np.exp(boot_ci(matched)).tolist(),
                                           "bins": "slope {<1,1-2,2-4,4-8,>8 deg} x curvature quintiles x |high-pass height| {<5,5-10,10-20,>20 nm}, "
                                                   "matrix pixels within ±3 µm"}
log("controls", J["topographic_control_domain_level"]["controlled_ratio"], J["topographic_control_domain_level"]["controlled_ratio_ci95"],
    J["topographic_control_matched_pixels"])

# (c) pixel-level: how much of the stiffness variance do topography terms explain inside the matrix?
mm_ = matrix_all & np.isfinite(hp)
Xp = np.c_[np.ones(mm_.sum()), hp[mm_], slope[mm_], curv[mm_], W["error_trace"][mm_]]
yp = W["stiffness_trace"][mm_]
okp = np.all(np.isfinite(Xp), 1) & np.isfinite(yp)
bp = np.linalg.lstsq(Xp[okp], yp[okp], rcond=None)[0]
J["matrix_pixel_topography_R2"] = float(1 - (yp[okp] - Xp[okp] @ bp).var() / yp[okp].var())

# =================================================================== 5. edges: tip convolution and scan-direction lag
dist_out = ndi.distance_transform_edt(~dark) * p_
dist_in = ndi.distance_transform_edt(dark) * p_
sd_ = np.where(dark, -dist_in, dist_out)
bins_e = np.arange(-0.6, 0.81, 0.04)
prof = {}
for dn in ("trace", "retrace"):
    v = W[f"stiffness_{dn}"]
    ok_ = valid_all & np.isfinite(v)
    idx = np.digitize(sd_[ok_], bins_e)
    prof[dn] = [float(np.nanmedian(v[ok_][idx == i])) if (idx == i).sum() > 30 else np.nan for i in range(1, len(bins_e))]
pc_ = np.array(prof["trace"])
lo_, hi_ = np.nanmin(pc_), np.nanmax(pc_)
xc_ = 0.5 * (bins_e[1:] + bins_e[:-1])
# the interior profile is not monotonic (domain centres read stiffer than the zone just inside the edge), so the
# crossings are searched outward from the profile minimum
i_min = int(np.nanargmin(pc_))
after = np.arange(len(pc_)) >= i_min
t10 = xc_[np.nanargmax(after & (pc_ > lo_ + 0.1 * (hi_ - lo_)))]; t90 = xc_[np.nanargmax(after & (pc_ > lo_ + 0.9 * (hi_ - lo_)))]
J["edges"] = {"profile_bins_um": xc_.tolist(), "profile_trace_logS": prof["trace"], "profile_retrace_logS": prof["retrace"],
              "transition_10_90_um": float(t90 - t10), "profile_minimum_at_um": float(xc_[i_min]),
              "interior_centre_over_minimum": float(np.exp(pc_[0] - pc_[i_min])),
              "note": "signed distance to the BSD domain boundary (negative inside). The 10-90 % width combines BSD segmentation blur, "
                      "registration error (~0.1 µm) and tip/contact size; it is far larger than a 5 nm nominal tip. Bins deeper than ~0.4 µm "
                      "inside come only from the largest domains, so the stiffer 'centre' is partly a selection effect."}

# =================================================================== 6. sensitivity: segmentation threshold, erosion, registration shift
sens = []
for zt in (-1.5, -2.0, -2.5, -3.0):
    dm, _ = segment(zt)
    for er in (0, 2, 4):
        rws = domain_table(dm, erode=er)
        if len(rws) >= 5:
            sens.append({"z_threshold": zt, "erosion_px": er, "n": len(rws), "median_ratio": float(np.exp(np.median([r["dlogS_trace"] for r in rws])))})
for dy in (-4, 0, 4):
    for dx in (-4, 0, 4):
        if dx == 0 and dy == 0:
            continue
        rws = domain_table(dark, shift=(dy, dx))
        sens.append({"z_threshold": -2.0, "erosion_px": 2, "shift_px": [dy, dx], "shift_um": float(np.hypot(dy, dx) * p_), "n": len(rws),
                     "median_ratio": float(np.exp(np.median([r["dlogS_trace"] for r in rws])))})
J["sensitivity"] = sens
mr = [s["median_ratio"] for s in sens]
J["sensitivity_range_median_ratio"] = [float(min(mr)), float(max(mr))]
log("sensitivity range", J["sensitivity_range_median_ratio"])

# =================================================================== 7. curves on the FIRE map; broad field
fire_lt = np.log(np.clip(raw["stiffness_trace"], 1, None))
dom_fire = np.zeros_like(fire_lt, bool)
st_sm = ndi.gaussian_filter(fire_lt, 1.0)
thr_soft = filters.threshold_otsu(st_sm)
soft_fire = st_sm < thr_soft
for a in cur:
    if a["field"] != "fine FIRE field":
        a["fire_logS_at_curve"] = np.nan; a["fire_soft_at_curve"] = None
        continue
    c_, r_ = ff.to_pix(a["x_um"], a["y_um"])
    ci, ri = int(round(c_)), int(round(r_))
    w_ = (slice(max(ri - 2, 0), ri + 3), slice(max(ci - 2, 0), ci + 3))
    a["fire_logS_at_curve"] = float(np.median(fire_lt[w_]))
    a["fire_soft_at_curve"] = bool(soft_fire[w_].mean() > 0.5)
    dmin = ndi.distance_transform_edt(~soft_fire)[ri, ci] * ff.px if not soft_fire[ri, ci] else 0.0
    a["distance_to_soft_domain_um"] = float(dmin)
J["curves_on_fire_map"] = [{k: a[k] for k in ("id", "slope_app_mV_per_um", "pull_off_mV", "phase_of_session", "fire_logS_at_curve",
                                              "fire_soft_at_curve", "distance_to_soft_domain_um") if k in a} for a in cur if a["field"] == "fine FIRE field"]
soft_curve = np.array([a["slope_app_mV_per_um"] < 40 for a in cur if a["field"] == "fine FIRE field"])
soft_map = np.array([a["fire_soft_at_curve"] for a in cur if a["field"] == "fine FIRE field"])
J["curve_map_agreement"] = {"n": int(len(soft_curve)), "agree": int(np.sum(soft_curve == soft_map)),
                            "note": "curve positions are AFM stage coordinates in the same scanner frame as the FIRE map; "
                                    "this is a check of curve-to-map localisation, not of calibration"}
from scipy.stats import binom  # noqa: E402
post = [a for a in cur if a["phase_of_session"] == "after SEM/EDS exposure"]
pre = [a for a in cur if a["phase_of_session"] == "before FIRE scan"]
k_post = sum(bool(a["fire_soft_at_curve"]) for a in post)
soft_frac_map = float(soft_fire.mean())
J["curve_map_agreement"].update({
    "before_FIRE_curves_agree": f"{sum((a['slope_app_mV_per_um'] < 40) == a['fire_soft_at_curve'] for a in pre)}/{len(pre)}",
    "after_SEM_curves_on_FIRE_soft_pixels": f"{k_post}/{len(post)}", "soft_area_fraction_of_map": soft_frac_map,
    "p_chance_at_least_that_many_on_soft (binomial)": float(binom.sf(k_post - 1, len(post), soft_frac_map)),
    "after_SEM_curves_with_soft_slope": sum(a["slope_app_mV_per_um"] < 40 for a in post),
    "interpretation": "post-SEM curves were placed on FIRE-soft (domain) sites far more often than chance, yet every one shows a stiff "
                      "contact and 2.5-3x higher pull-off.  Either the stage did not return to the same sample point after ~12 h and the "
                      "SEM/EDS session (relocation error >= domain size), or electron exposure modified the domains (cross-linking / "
                      "carbon contamination stiffens PE and raises adhesion).  The data cannot separate the two."})
log("curves on map", J["curve_map_agreement"], [(a["id"], a.get("fire_soft_at_curve"), round(a.get("distance_to_soft_domain_um", np.nan), 2)) for a in cur if a["field"] == "fine FIRE field"])

broad = {}
for dn, i_ in (("trace", 0), ("retrace", 1)):
    broad[dn] = np.log(np.clip(M.read_layer(f, f"{G_BROAD}/{grp(G_BROAD, 10)}", i_), 1, None))
from sklearn.mixture import GaussianMixture  # noqa: E402
gm = {}
for nm_, arr in (("fine", fire_lt), ("broad", broad["trace"])):
    v = arr[np.isfinite(arr)].ravel()[::7].reshape(-1, 1)
    g_ = GaussianMixture(2, random_state=0).fit(v)
    mu_ = np.sort(g_.means_.ravel())
    gm[nm_] = {"mode_ratio_soft_over_stiff": float(np.exp(mu_[0] - mu_[1])), "soft_fraction": float(g_.weights_[np.argmin(g_.means_.ravel())]),
               "median_nN_per_um": float(np.exp(np.median(v)))}
J["fields_gmm"] = gm
J["broad_trace_retrace_r"] = float(np.corrcoef(broad["trace"][:, 10:-10].ravel(), broad["retrace"][:, 10:-10].ravel())[0, 1])
log("GMM", gm)

# =================================================================== 8. hypothetical arithmetic with nominal values (labelled)
mat_ks = float(np.exp(np.median(D["matrix_logS"]))) / 1000.0            # nN/µm -> N/m
F_sp = K_NOM * float(m0["afm_setpoint"])                                  # nN if setpoint were a deflection
nominal_case = []
for R_h in (5, 10, 20, 40):
    for F_h in (0.5 * F_sp, F_sp, 2 * F_sp):
        e_m, _ = M.hertz_dmt_modulus(mat_ks, F_h, R_h)
        e_d, _ = M.hertz_dmt_modulus(mat_ks * J["domains"]["stiffness_ratio_trace_median"], F_h, R_h)
        nominal_case.append({"R_nm": R_h, "load_nN": F_h, "E_matrix_GPa": float(e_m), "E_domain_GPa": float(e_d)})
J["hypothetical_FIRE_as_hertz_contact_stiffness"] = {
    "status": "HYPOTHETICAL: assumes FIRE stiffness equals the Hertzian contact stiffness, the setpoint is a deflection, k and R nominal",
    "matrix_FIRE_stiffness_N_per_m": mat_ks, "load_if_setpoint_is_deflection_nN": F_sp, "table": nominal_case,
    "E_matrix_range_GPa": [min(r["E_matrix_GPa"] for r in nominal_case), max(r["E_matrix_GPa"] for r in nominal_case)],
    "E_domain_range_GPa": [min(r["E_domain_GPa"] for r in nominal_case), max(r["E_domain_GPa"] for r in nominal_case)],
    "modulus_ratio_implied_by_hertz_at_equal_load": float(J["domains"]["stiffness_ratio_trace_median"] ** 1.5),
    "sensitivities": "d lnE / d ln k_s = 3/2 ; d lnE / d lnR = -1/2 ; d lnE / d lnF = -1/2 (Hertz, fixed contact stiffness)"}
J["identifiability"] = {
    "absolute_modulus": "NOT identifiable",
    "reasons": ["S is uncalibrated and provably wrong (stored 14.55 > bound %.2f nm/mV); contact stiffness from a curve "
                "k_s = k r/(1-r), r = S*slope/1000, diverges as S -> bound, so any matrix modulus from ~0 to infinity is "
                "compatible with the curves" % S_MAX,
                "k is nominal; beam-theory and Sader estimates differ by a factor %.1f" % J["spring_constant_estimates_hypothetical"]["spread_factor"],
                "tip radius is nominal (5 nm) and untested; E ~ R^-1/2",
                "FIRE peak force, contact point and the FIRE transfer function are not stored, so FIRE stiffness cannot be inverted",
                "no reference sample was measured"],
    "reliable": ["domain/matrix ORDER of stiffness (100 % of domains softer, trace and retrace)",
                 "relative FIRE stiffness ratio as an instrument-output ratio (not a modulus ratio)",
                 "calibration-free curve slope ratio soft/stiff",
                 "adhesion RATIO domain/matrix within one map (k and S cancel)",
                 "topographic relief (Z sensor) of domains"]}

# =================================================================== figures
from fsw.plotting import plt as _plt  # noqa: E402,F401
x0, x1 = sf.to_world(0, 0)[0], sf.to_world(SH[1], 0)[0]
y0, y1 = sf.to_world(0, 0)[1], sf.to_world(0, SH[0])[1]
ext = [x0, x1, y1, y0]
# P01 relative maps
fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
med_m = np.exp(np.nanmedian(W["stiffness_trace"][matrix_all]))
im = ax[0, 0].imshow(np.exp(W["stiffness_trace"]) / med_m, extent=ext, cmap="viridis", vmin=0, vmax=1.5)
plt.colorbar(im, ax=ax[0, 0], fraction=0.046, label="FIRE stiffness / matrix median (relative, uncalibrated)")
ax[0, 0].set_title("Relative FIRE stiffness (trace, registered by topography)")
im = ax[0, 1].imshow(W["adhesion_trace"] / np.nanmedian(W["adhesion_trace"][matrix_all]), extent=ext, cmap="magma", vmin=0.3, vmax=1.4)
plt.colorbar(im, ax=ax[0, 1], fraction=0.046, label="adhesion / matrix median (relative)")
ax[0, 1].set_title("Relative adhesion (k, S cancel in the ratio)")
im = ax[0, 2].imshow(np.where(in_fire, hp, np.nan), extent=ext, cmap="cividis", vmin=-30, vmax=50)
plt.colorbar(im, ax=ax[0, 2], fraction=0.046, label="height (nm), 2 µm high-pass of FIRE topography")
ax[0, 2].set_title("Topography (Z sensor; a ~100 nm column step in the raw\nFIRE topography is removed by the high-pass, relief is measured locally)")
im = ax[1, 0].imshow(np.where(vb, S_, np.nan), extent=ext, cmap="gray")
ax[1, 0].contour(np.linspace(x0, x1, SH[1]), np.linspace(y0, y1, SH[0]), dark.astype(float), [0.5], colors="c", linewidths=0.4)
ax[1, 0].set_title(f"BSD sum with BSD-defined domains ({len(dom)} measured) — independent of FIRE")
im = ax[1, 1].imshow(np.abs(W["error_trace"]), extent=ext, cmap="inferno", vmax=np.nanpercentile(np.abs(W["error_trace"]), 99))
plt.colorbar(im, ax=ax[1, 1], fraction=0.046, label="|error signal| (µm)")
ax[1, 1].set_title("Feedback error (QC)")
for a in cur:
    if a["field"] == "fine FIRE field":
        col = "r" if a["slope_app_mV_per_um"] < 40 else "w"
        for a_ in (ax[0, 0], ax[1, 0]):
            a_.plot(a["x_um"], a["y_um"], "o", mfc="none", mec=col, ms=7, mew=1.2)
            a_.text(a["x_um"] + 0.3, a["y_um"], str(a["id"]), color=col, fontsize=6)
ax[1, 2].hist(np.exp(W["stiffness_trace"][valid_all & ~dark]).ravel() / med_m, 120, range=(0, 2), histtype="step", color="k", density=True, label="matrix (BSD)")
ax[1, 2].hist(np.exp(W["stiffness_trace"][valid_all & ndi.binary_erosion(dark, iterations=2)]).ravel() / med_m, 120, range=(0, 2), histtype="step", color="r", density=True, label="domain interiors (BSD)")
ax[1, 2].set_xlabel("FIRE stiffness / matrix median"); ax[1, 2].legend(frameon=False); ax[1, 2].set_title("Distributions (pixels, illustrative; inference is per domain)")
for a_ in ax.ravel()[:5]:
    a_.set_xlabel("stage x (µm)")
fig.suptitle("Circles: force-curve positions (red = soft contact slope). No modulus map is shown: absolute modulus is not identifiable from these data.", fontsize=8)
fig.tight_layout(); save(fig, OUT / "P01_relative_maps.png", dpi=DPI)

# P02 force curves
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for c in curves:
    a = [q for q in cur if q["id"] == c["id"]][0]
    if a["field"] != "fine FIRE field":
        continue
    col = "r" if a["slope_app_mV_per_um"] < 40 else ("C0" if a["phase_of_session"] == "before FIRE scan" else "0.5")
    z0 = c["x_app"].min()
    ax[0].plot((c["x_app"] - z0) * 1000, c["y_app"] - a["baseline_mV"], color=col, lw=0.7)
    ax[0].plot((c["x_ret"] - z0) * 1000, c["y_ret"] - a["baseline_mV"], color=col, lw=0.7, ls="--")
ax[0].set_xlim(-2, 60); ax[0].set_xlabel("Z above turn-around (nm, Z sensor)"); ax[0].set_ylabel("deflection − baseline (mV)")
ax[0].set_title("Fine-field curves 4–15 (solid approach, dashed retract)\nred: soft contact (4, 6); blue: before FIRE; grey: after SEM/EDS")
zz = np.linspace(0, 14, 10)
ax[0].plot(zz, 1.02 - zz / S_NOM, "k:", lw=1.2, label=f"rigid sample if S = {S_NOM:.2f} nm/mV (stored)")
ax[0].plot(zz, 1.02 - zz / S_MAX, "k-", lw=1.0, label=f"rigid sample if S = {S_MAX:.2f} (bound): steepest possible")
ax[0].legend(frameon=False, fontsize=6)
ids = [a["id"] for a in cur]
ax[1].bar(ids, [a["slope_app_mV_per_um"] for a in cur], color=["r" if a["slope_app_mV_per_um"] < 40 else "C0" for a in cur], label="approach")
ax[1].plot(ids, [a["slope_ret_mV_per_um"] for a in cur], "k_", ms=12, label="retract")
ax[1].axhline(1000 / S_NOM, color="k", ls=":", label=f"max possible slope if S = {S_NOM:.2f}: {1000 / S_NOM:.1f} mV/µm")
ax[1].set_xlabel("curve"); ax[1].set_ylabel("contact slope (mV/µm)"); ax[1].legend(frameon=False, fontsize=6)
ax[1].set_title("Slopes above the dotted line are impossible with the stored S")
ax[2].scatter([a["pull_off_mV"] for a in cur], [a["stored_adhesion_nN"] for a in cur], c=["r" if a["slope_app_mV_per_um"] < 40 else "C0" for a in cur])
xx_ = np.linspace(0, 1.3, 10)
ax[2].plot(xx_, K_NOM * S_NOM * xx_, "k--", lw=0.8, label="k_nom · S_nom · pull-off")
for a in cur:
    ax[2].text(a["pull_off_mV"] + 0.01, a["stored_adhesion_nN"], str(a["id"]), fontsize=6)
ax[2].set_xlabel("pull-off (mV, this analysis)"); ax[2].set_ylabel("stored 'Adhesion' (nN)"); ax[2].legend(frameon=False, fontsize=6)
ax[2].set_title("Stored adhesion is nominal-calibration arithmetic\n(curves 8–15 after SEM/EDS: ×2.5–3, confounded with time/e-beam)")
fig.tight_layout(); save(fig, OUT / "P02_force_curves_and_S_bound.png", dpi=DPI)

# P03 trace/retrace
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ok_ = valid_all
hb2 = ax[0].hist2d(W["stiffness_trace"][ok_][::5], W["stiffness_retrace"][ok_][::5], bins=120, cmap="Greys", cmin=1)
lim = np.nanpercentile(W["stiffness_trace"][ok_], [0.5, 99.5])
ax[0].plot(lim, lim, "r--", lw=0.6); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
ax[0].set_xlabel("ln FIRE stiffness, trace"); ax[0].set_ylabel("ln FIRE stiffness, retrace"); ax[0].set_title("Pixels (both registered by topography)")
ax[1].scatter(ratio_t, ratio_r, s=12)
ax[1].plot([0, 0.5], [0, 0.5], "r--", lw=0.6); ax[1].set_xlim(0, 0.5); ax[1].set_ylim(0, 0.5); ax[1].set_xlabel("domain/matrix ratio, trace"); ax[1].set_ylabel("retrace")
ax[1].set_title(f"Per domain: r(log) = {J['domains']['trace_retrace_r_log_ratio']:.2f}, n = {len(dom)}")
ax[2].plot(lags * ff.px * 1000, cc_, "o-"); ax[2].set_xlabel("fast-axis lag (nm)"); ax[2].set_ylabel("row-wise correlation")
ax[2].set_title(f"Trace/retrace lag {lag_px} px = {lag_px * ff.px * 1000:.0f} nm")
fig.tight_layout(); save(fig, OUT / "P03_trace_retrace.png", dpi=DPI)

# P04 topography vs stiffness, slope/curvature, controls
fig, ax = plt.subplots(1, 4, figsize=(17, 4))
ax[0].scatter(D["dH_nm"], ratio_t, s=14)
ax[0].set_xlabel("domain relief ΔH (nm)"); ax[0].set_ylabel("stiffness ratio (trace)"); ax[0].set_title("Relief vs stiffness ratio")
ax[1].scatter(D["slope_dom_deg"] - D["slope_ring_deg"], ratio_t, s=14, c="C1")
ax[1].set_xlabel("slope difference domain − ring (°)"); ax[1].set_title("Slope vs stiffness ratio")
ax[2].scatter(D["curv_dom"] - D["curv_ring"], ratio_t, s=14, c="C2")
ax[2].set_xlabel("curvature difference (a.u.)"); ax[2].set_title("Curvature vs stiffness ratio")
TC = J["topographic_control_domain_level"]; MP = J["topographic_control_matched_pixels"]
lbl = ["raw (trace)", "raw (retrace)", "regression-controlled", "slope/curvature/height matched"]
est = [J["domains"]["stiffness_ratio_trace_median"], J["domains"]["stiffness_ratio_retrace_median"], TC["controlled_ratio"], MP["matched_ratio_median"]]
cis = [J["domains"]["ci95_bootstrap_domains"], J["domains"]["ci95_retrace"], TC["controlled_ratio_ci95"], MP["ci95"]]
for i, (e, c_) in enumerate(zip(est, cis)):
    ax[3].errorbar(e, i, xerr=[[e - c_[0]], [c_[1] - e]], fmt="o", capsize=3)
ax[3].set_yticks(range(4), lbl); ax[3].invert_yaxis(); ax[3].axvline(1, color="0.6", lw=0.5)
ax[3].set_xlabel("domain / matrix FIRE stiffness (95 % CI over domains)"); ax[3].set_title("Contrast after topographic control")
fig.tight_layout(); save(fig, OUT / "P04_topography_controls.png", dpi=DPI)

# P05 edges + sensitivity
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(xc_, np.exp(np.array(prof["trace"])) / med_m, "o-", ms=3, label="trace")
ax[0].plot(xc_, np.exp(np.array(prof["retrace"])) / med_m, "s-", ms=3, label="retrace")
ax[0].axvline(0, color="0.5", lw=0.5); ax[0].set_xlabel("signed distance to BSD domain boundary (µm, <0 inside)")
ax[0].set_ylabel("median FIRE stiffness / matrix median"); ax[0].legend(frameon=False)
ax[0].set_title(f"Edge profile: 10–90 % width {J['edges']['transition_10_90_um']:.2f} µm")
for s in sens:
    mk = "o" if "shift_px" not in s else "x"
    xlab = f"z<{s['z_threshold']}, er{s['erosion_px']}" if "shift_px" not in s else f"shift {s['shift_px']}"
    ax[1].plot(s["median_ratio"], xlab, mk, color="k" if mk == "o" else "C3")
ax[1].tick_params(axis="y", labelsize=6); ax[1].set_xlabel("median domain/matrix ratio")
ax[1].set_title("Segmentation and registration sensitivity")
fig.tight_layout(); save(fig, OUT / "P05_edges_and_sensitivity.png", dpi=DPI)

# P06 calibration uncertainty / hypothetical bracket
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
Sg = np.linspace(0.3, 0.999, 200) * S_MAX
for s_, col, lab in ((s_mat, "C0", f"stiff curves (slope {s_mat:.0f} mV/µm)"), (s_dom, "r", f"soft curves (slope {s_dom:.0f} mV/µm)")):
    ax[0].semilogy(Sg, M.sample_stiffness(s_, K_NOM, Sg), color=col, label=lab)
ax[0].axvline(S_MAX, color="k", ls="--", lw=0.7); ax[0].text(S_MAX, 2, " bound", fontsize=7)
ax[0].axvline(S_NOM, color="k", ls=":", lw=0.7); ax[0].text(S_NOM, 2, " stored", fontsize=7)
ax[0].set_xlabel("deflection sensitivity S (nm/mV) — UNKNOWN"); ax[0].set_ylabel("sample contact stiffness (N/m), k = 11.85 nominal")
ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("Non-identifiability: contact stiffness diverges as S → bound")
for lab, col in (("stiff (matrix-like) curves", "C0"), ("soft (domain-like) curves", "r")):
    e_ = np.array([b["E_dmt_GPa"] for b in br if b["curve_group"] == lab]); sf_ = np.array([b["S_over_bound"] for b in br if b["curve_group"] == lab])
    ax[1].scatter(sf_ + (0.005 if col == "r" else 0), e_, s=8, color=col, alpha=0.6, label=lab)
ax[1].set_yscale("log"); ax[1].set_xlabel("assumed S / bound"); ax[1].set_ylabel("DMT modulus (GPa)")
ax[1].axhspan(2.8, 3.5, color="C0", alpha=0.1); ax[1].axhspan(0.1, 0.3, color="r", alpha=0.1)
ax[1].text(0.5, 3.0, "PS literature", fontsize=6, color="C0"); ax[1].text(0.5, 0.15, "LDPE literature", fontsize=6, color="r")
ax[1].legend(frameon=False, fontsize=6)
ax[1].set_title("HYPOTHETICAL bracket: k ∈ {6, 11.85, 20} N/m, R ∈ {5–40} nm\n(literature bands shown for orientation only, NOT used to calibrate)")
NC = J["hypothetical_FIRE_as_hertz_contact_stiffness"]["table"]
for R_h, mk in zip((5, 10, 20, 40), "os^D"):
    rows_ = [r for r in NC if r["R_nm"] == R_h]
    ax[2].plot([r["load_nN"] for r in rows_], [r["E_matrix_GPa"] for r in rows_], mk + "-", color="C0", label=f"matrix, R={R_h} nm")
    ax[2].plot([r["load_nN"] for r in rows_], [r["E_domain_GPa"] for r in rows_], mk + "--", color="r")
ax[2].set_yscale("log"); ax[2].set_xlabel("assumed peak load (nN)"); ax[2].set_ylabel("Hertz modulus (GPa)")
ax[2].legend(frameon=False, fontsize=6); ax[2].set_title("HYPOTHETICAL: FIRE stiffness read as Hertz contact stiffness\n(solid matrix, dashed domains)")
fig.tight_layout(); save(fig, OUT / "P06_calibration_uncertainty.png", dpi=DPI)
log("figures written")

# =================================================================== material identification and protocol
J["material_identification"] = {
    "assignment": "domains LDPE-like, matrix PS-like (provisional)",
    "evidence": [
        f"FIRE: {J['domains']['fraction_domains_softer_trace']:.0%} of {len(dom)} BSD-defined domains softer than their matrix ring; median ratio "
        f"{J['domains']['stiffness_ratio_trace_median']:.2f} (95 % CI {J['domains']['ci95_bootstrap_domains'][0]:.2f}–{J['domains']['ci95_bootstrap_domains'][1]:.2f}); "
        "glassy PS (E ~3 GPa) is far stiffer than LDPE (~0.1–0.3 GPa)",
        f"force curves: two independent soft contacts (curves 4, 6; slope ratio {s_dom / s_mat:.2f} vs stiff curves)",
        f"relief: domains raised by a median {J['domains']['relief_dH_nm_median']:.0f} nm ({J['domains']['fraction_domains_raised']:.0%} raised); "
        "the QD-collaboration thesis on a PS-LDPE reference sample reports LDPE islands above the PS matrix in tapping mode (Jangid 2024)",
        f"adhesion: domains {J['domains']['adhesion_ratio_median']:.2f}× the matrix; LDPE has a lower surface energy (~31–33 mJ/m²) than PS (~40 mJ/m²)",
        "BSD: domains darker; PS has higher mean Z and density than LDPE (previous analysis, effect size −11 MAD)",
        "sample name in metadata: 'LDE-PS'"],
    "alternatives_not_excluded": ["domains could be PS in an LDPE matrix only if the matrix were the minority phase - "
                                  f"domain area fraction {J['domains']['area_fraction_domains_in_fire']:.2f} argues against",
                                  "soft contrast from thinner film over a compliant substrate, or from surface contamination layers",
                                  "BSD darkness from charging/thickness rather than Z",
                                  "FIRE sign inversion reported on some QD systems (Jangid 2024) - here curves 4/6 independently confirm the soft sign"],
    "confidence": "moderate for the relative assignment (four independent signals agree); no absolute modulus"}
J["calibration_protocol"] = [
    "1. Spring constant: thermal-noise spectrum of the free lever in the instrument (Hutter & Bechhoefer 1993) and, in air before pump-down, "
    "the Sader method with measured f0 and Q (Sader et al. 1999); accept if the two agree within 10 %.",
    "2. Deflection sensitivity: 10 force curves on sapphire or Si (rigid) at the same trigger; S = 1000/slope; check S < bound from the sample curves.",
    "3. Tip radius: image a tip-characteriser (e.g. TipCheck / Nioprobe) or blind tip reconstruction (Villarrubia 1997) before and after the polymer map.",
    "4. Reference polymer: PS-LDPE-12M or a PS film of known modulus measured with the same probe and FIRE settings; report recovered/nominal.",
    "5. FIRE transfer: record force curves at 20-50 map pixels (10 domains, 10 matrix) immediately before FIRE; fit DMT/JKR after Tabor check; "
    "compare with the FIRE stiffness at the same pixels to obtain a FIRE->contact-stiffness curve.",
    "6. Order: all mechanics BEFORE any electron exposure (the 2.5-3x adhesion jump after SEM/EDS is otherwise confounded).",
    "7. Store k, S, R, peak force, setpoint meaning, T and pressure in the file; flag each as measured/nominal."]
J["outputs"] = sorted(p.name for p in OUT.glob("*"))
dump_json(J, OUT / "mech_summary.json")
log("done")
