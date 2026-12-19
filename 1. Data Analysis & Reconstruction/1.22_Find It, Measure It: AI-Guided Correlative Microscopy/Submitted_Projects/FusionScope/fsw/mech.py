"""AFM nanomechanics helpers: native FusionScope (.fsexp, HDF5) reading, force-curve
analysis and contact mechanics *with explicit calibration status*.

Nothing in this module invents a calibration constant.  Functions that need the
cantilever spring constant k (N/m), the deflection sensitivity S (nm/mV) or the tip
radius R (nm) take them as arguments; callers decide whether a value is a stored
nominal value, a physical bound derived from the data, or a labelled hypothesis.

Conventions of the native curves (verified on all 15 curves of Hackathon 7.0.fsexp)
----------------------------------------------------------------------------------
``RawPairs_FD`` is a (1, 4096) record with fields x, y1, y2:
* x  = Z-sensor position (µm); the first 3/4 of the samples are the approach
  (x decreasing, tip moving towards the sample), the rest the retract;
* y1 = cantilever deflection signal (mV) during approach (NaN during retract);
* y2 = deflection signal (mV) during retract (NaN during approach).
The approach stops at the trigger (``trigger`` mV above the free baseline).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ native file reading


def open_fsexp(path):
    import h5py
    return h5py.File(Path(path), "r")


def region_table(f):
    """One row per (region, channel) with names, units, shapes and key scan parameters."""
    rows = []
    for rk in f["PipelineData"]:
        rg = f["PipelineData"][rk]
        ri = json.loads(rg.attrs["REGION_INFO"])
        for fk in rg["SourceFrames"]:
            g = rg["SourceFrames"][fk]
            l0 = json.loads(g.attrs["IMAGE_LAYERS_JSON_0"])
            fi = json.loads(g.attrs["FRAME_INFO"])
            m = fi.get("meta_data_raw_0", {})
            raw = g.get("Raw")
            rows.append({"group": f"PipelineData/{rk}/SourceFrames/{fk}", "region": ri.get("regionName"),
                         "channel": l0.get("name", "").replace(" (Trace)", ""), "units": l0.get("units"),
                         "n_layers": len(raw) if raw is not None else 0,
                         "shape": list(raw[list(raw)[0]].shape) if raw is not None and len(raw) else None,
                         "x_um": [fi.get("xStart"), fi.get("xEnd")], "y_um": [fi.get("yStart"), fi.get("yEnd")],
                         "timeStamp": m.get("timeStamp"),
                         "afm_mode": m.get("afm_mode"), "setpoint": m.get("afm_setpoint"), "setpoint_units": m.get("afm_setpoint_units"),
                         "excitation_kHz": m.get("afm_excitationFrequency"), "excitation_amp": m.get("afm_excitationAmplitude"),
                         "line_Hz": m.get("afm_lineFrequency"), "tip_serial": m.get("afm_tip_serial_number"),
                         "pipeline": [json.loads(c)["componentName"] for c in json.loads(fi["pipeline_string"])["components"]]
                         if fi.get("pipeline_string") else None})
    return rows


def frame_meta(f, group):
    return json.loads(f[group].attrs["FRAME_INFO"])


def read_layer(f, group, direction=0):
    """Raw (unprocessed) layer: 0 = trace, 1 = retrace."""
    return np.asarray(f[group]["Raw"][f"DataIndex_{direction}"], float)


def read_curves(f):
    out = []
    A = f["SpectralData/AFM"]
    for k in sorted(A, key=lambda s: int(s.split("_")[0])):
        g = A[k]
        r = g["RawPairs_FD"][0]
        x, y1, y2 = (np.asarray(r[n], float) for n in ("x", "y1", "y2"))
        app = np.isfinite(y1)
        ret = np.isfinite(y2)
        md = json.loads(g.attrs["AFM_SHARED_CURVE_METADATA"])
        pos = g["Positions"][0]
        out.append({"id": int(k.split("_")[0]), "x_app": x[app], "y_app": y1[app], "x_ret": x[ret], "y_ret": y2[ret],
                    "pos_xy_um": (float(pos["x"]), float(pos["y"])), "timestamp": int(g["Timestamps"][0]),
                    "stored": {n: float(g[n][0]) for n in ("Adhesion", "FitSlope", "FitOffset", "LinfitR2", "HertzAmplitude",
                                                            "DmtAmplitude", "SneddonAmplitude", "Indentation", "Stiffness")},
                    "status": int(g["Status"][0]), "meta": md})
    return out


# ------------------------------------------------------------------ force-curve analysis (signal units only)


def analyse_curve(c, base_frac=0.6, fit_lo=0.3, fit_hi=0.9):
    """Calibration-free description of one curve, in mV and µm.

    baseline   median of the first ``base_frac`` of the approach (free cantilever)
    noise      1.4826 * MAD of that segment
    snap_in    baseline - minimum deflection before contact (attractive jump), mV
    slope_app  dV/d(-Z) (mV/µm) fitted on approach points between fit_lo and fit_hi of the
               rise from the snap-in minimum to the trigger (avoids the contact-point region)
    slope_ret  same on the retract while still in repulsive contact
    pull_off   baseline - minimum retract deflection (mV)
    z_contact  Z where the approach first exceeds baseline + 3 noise after the snap-in
    """
    xa, ya, xr, yr = c["x_app"], c["y_app"], c["x_ret"], c["y_ret"]
    n0 = int(base_frac * len(ya))
    b = float(np.median(ya[:n0]))
    noise = float(1.4826 * np.median(np.abs(ya[:n0] - b)))
    i_min = int(np.argmin(ya))
    top = float(ya[-1])
    rise = top - ya[i_min]
    seg = np.arange(i_min, len(ya))
    sel = seg[(ya[seg] >= ya[i_min] + fit_lo * rise) & (ya[seg] <= ya[i_min] + fit_hi * rise)]
    if len(sel) >= 5:
        pa = np.polyfit(-xa[sel], ya[sel], 1)
        res = ya[sel] - np.polyval(pa, -xa[sel])
        r2a = 1 - res.var() / ya[sel].var()
    else:
        pa, r2a = (np.nan, np.nan), np.nan
    # retract: points from the start of retract until the deflection drops below baseline
    j_end = int(np.argmax(yr < b)) if np.any(yr < b) else len(yr)
    rs = np.arange(0, max(j_end, 1))
    rr = rs[(yr[rs] >= b + fit_lo * (yr[0] - b)) & (yr[rs] <= b + fit_hi * (yr[0] - b))]
    pr = np.polyfit(-xr[rr], yr[rr], 1) if len(rr) >= 5 else (np.nan, np.nan)
    above = np.nonzero(ya[i_min:] > b + 3 * max(noise, 1e-3))[0]
    z_contact = float(xa[i_min + above[0]]) if len(above) else np.nan
    return {"baseline_mV": b, "noise_mV": noise, "snap_in_mV": float(b - ya[:len(ya)].min()),
            "slope_app_mV_per_um": float(pa[0]), "slope_app_R2": float(r2a), "n_fit_app": int(len(sel)),
            "slope_ret_mV_per_um": float(pr[0]), "n_fit_ret": int(len(rr)),
            "pull_off_mV": float(b - yr.min()), "trigger_rel_mV": float(top - b),
            "z_contact_um": z_contact, "z_turn_um": float(xa.min()),
            "z_indent_signal_um": float(z_contact - xa.min()) if np.isfinite(z_contact) else np.nan}


# ------------------------------------------------------------------ contact mechanics (needs k, S, R)


def force_nN(dV_mV, k_N_per_m, S_nm_per_mV):
    """F = k * S * dV  (N/m * nm = nN)."""
    return k_N_per_m * S_nm_per_mV * dV_mV


def sensitivity_upper_bound(slope_mV_per_um):
    """Deflection cannot exceed Z travel on any sample: S * |dV/dZ| <= 1  ->  S <= 1000/|slope| nm/mV."""
    return 1000.0 / abs(slope_mV_per_um)


def sample_stiffness(slope_mV_per_um, k_N_per_m, S_nm_per_mV):
    """Series springs: r = dDefl/dZ = S*slope/1000;  k_s = k * r / (1 - r).  NaN if r >= 1 (impossible)."""
    r = S_nm_per_mV * abs(slope_mV_per_um) / 1000.0
    return np.where(r < 1, k_N_per_m * r / np.maximum(1 - r, 1e-12), np.nan)


def hertz_dmt_modulus(k_s_N_per_m, F_nN, R_nm, F_adh_nN=0.0, nu_s=0.35, E_tip_GPa=170.0, nu_tip=0.28):
    """Sample Young's modulus (GPa) from contact stiffness and load for a sphere (Hertz if F_adh=0, DMT otherwise).

    DMT: k_s = 2 E* a and (F + F_adh) = 4 E* a^3 / (3 R)  ->  a = sqrt(1.5 R (F+F_adh) / k_s),  E* = k_s / (2a).
    The tip compliance is removed with the stored nominal tip modulus.
    """
    Ft = (np.asarray(F_nN, float) + F_adh_nN) * 1e-9
    a = np.sqrt(1.5 * R_nm * 1e-9 * Ft / np.asarray(k_s_N_per_m, float))
    Es = np.asarray(k_s_N_per_m, float) / (2 * a)                 # Pa
    inv = 1 / Es - (1 - nu_tip ** 2) / (E_tip_GPa * 1e9)
    E = np.where(inv > 0, (1 - nu_s ** 2) / np.where(inv > 0, inv, np.nan), np.nan)
    return E / 1e9, a * 1e9


def tabor_parameter(F_adh_nN, R_nm, Estar_GPa, z0_nm=0.3, model="DMT"):
    """mu = (R w^2 / (E*^2 z0^3))^(1/3); w from pull-off (DMT: F = 2 pi R w; JKR: F = 1.5 pi R w).
    mu < 0.1 -> DMT applicable; mu > 5 -> JKR."""
    c = 2 * np.pi if model == "DMT" else 1.5 * np.pi
    w = F_adh_nN * 1e-9 / (c * R_nm * 1e-9)
    return (R_nm * 1e-9 * w ** 2 / ((Estar_GPa * 1e9) ** 2 * (z0_nm * 1e-9) ** 3)) ** (1 / 3)


def euler_bernoulli_k(f0_Hz, L_m, w_m, E=169e9, rho=2330.0):
    """Rectangular Si beam: t from f0 = 0.1615 (t/L^2) sqrt(E/rho), k = E w t^3 / (4 L^3).  Returns (k, t)."""
    t = f0_Hz * L_m ** 2 / (0.1615 * np.sqrt(E / rho))
    return E * w_m * t ** 3 / (4 * L_m ** 3), t


def sader_k(f0_Hz, Q, L_m, w_m, rho_f=1.18, eta=1.86e-5):
    """Sader (1999) rectangular-cantilever spring constant with the Sader (1998) hydrodynamic function
    (Maali et al. 2005 closed form for Im Gamma).  Valid only for Q measured *in air*."""
    Re = rho_f * 2 * np.pi * f0_Hz * w_m ** 2 / (4 * eta)
    # Maali et al., J. Appl. Phys. 97, 074907 (2005): Im(Gamma) ~ a1/sqrt(Re) + a2/Re
    G_im = 3.8018 / np.sqrt(Re) + 2.7364 / Re
    return 0.1906 * rho_f * w_m ** 2 * L_m * Q * G_im * (2 * np.pi * f0_Hz) ** 2
