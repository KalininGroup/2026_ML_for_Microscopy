"""Backend logic for AFM TRIAD — reuses the three standalone scientific engines.

No scientific algorithm is reimplemented here: SIMULATE calls thermal_drift.simulate,
ASSESS calls afm_quality.assess_pair/assess_image/corrupt_pair, RECONSTRUCT calls
force_recon.models/sampling/metrics/pipeline functions. This module only adapts inputs,
renders visualizations, and packages exports for the local web interface.
"""
from __future__ import annotations

import base64
import copy
import csv
import io
import json
import math
import os
import sys
import tempfile
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

APP_ROOT = Path(__file__).resolve().parent
DEMO_DIR = APP_ROOT / "demo"
CONFIG_DIR = APP_ROOT / "configs"


def _setup_paths():
    if getattr(sys, "frozen", False):
        return
    workspace = APP_ROOT.parent
    for rel in ["challenge-2.10/src", "challenge-1.12/src", "challenge-1.14/src", "shared-tools/afm_nhf_io"]:
        p = str((workspace / rel).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)


_setup_paths()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "font.weight": "bold",
    "axes.labelweight": "bold", "axes.titleweight": "bold", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "axes.edgecolor": "#1f2937",
    "axes.linewidth": 1.0, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.labelsize": 11.5, "axes.titlesize": 12.5, "legend.fontsize": 9.5, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
NAVY, TEAL, GOLD, RED, GREY = "#0B2545", "#0E7C86", "#D99A1E", "#B23A48", "#6B6B6B"
METHOD_COL = {"linear": "#6B6B6B", "pchip": "#D55E00", "cubic": "#009E73", "pca": "#0072B2"}
METHOD_LAB = {"linear": "Linear", "pchip": "PCHIP", "cubic": "Cubic spline", "pca": "Low-rank PCA"}


def _decode_payload(payload: dict) -> dict:
    if payload is None:
        return {}
    if isinstance(payload, dict):
        return payload
    raise ValueError("Request body must be a JSON object.")


def _num(d: dict, key: str, default: float, lo: float, hi: float, label: str | None = None) -> float:
    try:
        val = float(d.get(key, default))
    except Exception:
        raise ValueError(f"{label or key} must be a number.")
    if not np.isfinite(val) or val < lo or val > hi:
        raise ValueError(f"{label or key} must be between {lo} and {hi}.")
    return val


def _fig_b64(fig, dpi: int = 120) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _zip_b64(files: dict[str, str]) -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text.encode("utf-8"))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _bold_ticks(ax):
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")


def _frame(ax, grid_axis: str | None = "y"):
    for s in ["top", "bottom", "left", "right"]:
        ax.spines[s].set_visible(True)
    ax.tick_params(direction="in", top=True, right=True)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#DDDDDD", lw=0.6, zorder=0)
    _bold_ticks(ax)


def _html_esc(x) -> str:
    import html as _html
    return _html.escape(str(x if x is not None else ""))


def _html_table(headers: list[str], rows: list[list]) -> str:
    h = "".join(f"<th>{_html_esc(x)}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{_html_esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>"


def _make_report(module: str, title: str, subtitle: str, sections: list[tuple[str, str]], provenance: str) -> str:
    from datetime import datetime, timezone, timedelta
    now_ict = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S ICT")
    sec_html = "".join(f"<h2>{_html_esc(h)}</h2>{b}" for h, b in sections)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>AFM TRIAD — {_html_esc(module)} scientific report</title>
<style>body{{font-family:'Times New Roman',Times,serif;color:#111;background:#fff;max-width:920px;margin:32px auto;padding:0 24px;line-height:1.45}}h1{{font-size:26px;margin-bottom:4px;border-bottom:2px solid #111;padding-bottom:6px}}h2{{font-size:18px;margin-top:22px;margin-bottom:6px;border-bottom:1px solid #999;padding-bottom:2px}}.sub{{color:#333;margin-top:0}}table{{border-collapse:collapse;width:100%;margin:8px 0 12px;font-size:14px}}th,td{{border:1px solid #999;padding:5px 7px;text-align:left;vertical-align:top}}th{{background:#eee}}footer{{margin-top:26px;border-top:1px solid #999;padding-top:8px;font-size:12px;color:#444}}li{{margin:3px 0}}</style></head>
<body><h1>AFM TRIAD — {_html_esc(title)}</h1><p class="sub">{_html_esc(subtitle)}</p>{sec_html}
<footer>Generated locally by AFM TRIAD v1.0.0 · {_html_esc(now_ict)} · module {_html_esc(module)} · {_html_esc(provenance)}<br>Local offline research workbench. Synthetic demo inputs are not experimental data; limitations are stated explicitly in the report and About tab. No data left this computer.</footer></body></html>"""


def _csv_text(columns: list[str], arrays: list[np.ndarray]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(columns)
    n = len(arrays[0])
    for i in range(n):
        w.writerow([f"{float(a[i]):.6g}" if isinstance(a[i], (float, np.floating)) else a[i] for a in arrays])
    return buf.getvalue()


# =====================================================================================
# MODULE 01 — SIMULATE (Challenge 2.10 thermal drift digital twin)
# =====================================================================================
def _load_sim_json(name: str) -> dict:
    return json.loads((CONFIG_DIR / "sim" / name).read_text(encoding="utf-8"))


def _build_waypoint_programme(ambient: float, t_hold: float, heat_rate: float, hold_dur: float, cool_rate: float, settle: float) -> dict:
    heat_end = (t_hold - ambient) / heat_rate * 60.0
    hold_end = heat_end + hold_dur
    cool_end = hold_end + (t_hold - ambient) / cool_rate * 60.0
    end = cool_end + settle
    return {
        "schema_version": "1.0",
        "name": "custom_programme",
        "description": f"Custom synthetic programme: heat {ambient:g}->{t_hold:g} C at {heat_rate:g} C/min, hold {hold_dur:g} s, cool at {cool_rate:g} C/min, settle {settle:g} s.",
        "waypoints": [
            {"time_s": 0.0, "temperature_C": ambient},
            {"time_s": round(heat_end, 6), "temperature_C": t_hold},
            {"time_s": round(hold_end, 6), "temperature_C": t_hold},
            {"time_s": round(cool_end, 6), "temperature_C": ambient},
            {"time_s": round(end, 6), "temperature_C": ambient},
        ],
        "phases": [
            {"name": "heat", "start_s": 0.0, "end_s": round(heat_end, 6)},
            {"name": "hold", "start_s": round(heat_end, 6), "end_s": round(hold_end, 6)},
            {"name": "cool", "start_s": round(hold_end, 6), "end_s": round(cool_end, 6)},
            {"name": "settle", "start_s": round(cool_end, 6), "end_s": round(end, 6)},
        ],
    }


def _hold_phase(prog_cfg: dict) -> tuple[float, float]:
    for ph in prog_cfg.get("phases", []):
        if str(ph.get("name", "")).lower() == "hold":
            return float(ph["start_s"]), float(ph["end_s"])
    from thermal_drift import Programme
    p = Programme.from_config(prog_cfg)
    return float(p.hold_start_s), float(p.hold_end_s)


def _sim_plots(res, prog_cfg: dict, label: str) -> dict:
    t = res.time_s
    hold_s, hold_e = _hold_phase(prog_cfg)
    # --- thermal + sensors ---
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.2))
    ax = axes[0]
    ax.plot(t, res.T_programme_C, color="black", lw=1.8, ls="--", label="Prescribed stage programme")
    cols = {"stage": "#0072B2", "holder": "#D55E00", "scanner": "#009E73", "ambient": "#CC79A7"}
    for nid, vals in res.T_nodes_C.items():
        ax.plot(t, vals, lw=1.8, color=cols.get(nid, GREY), label=f"Internal: {nid}")
    ax.axvspan(hold_s, hold_e, color="#FDE7C3", alpha=0.55, zorder=0)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"Internal thermal response — {label}"); _frame(ax); ax.legend(ncol=3, loc="best")
    ax = axes[1]
    sc = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8C564B"]
    for i, ch in enumerate(res.sensors["channels"]):
        ax.plot(res.sensors["time_s"], ch["temperature_observed_C"], lw=1.4, color=sc[i % len(sc)], label=f"{ch['id']} observed")
    ax.axvspan(hold_s, hold_e, color="#FDE7C3", alpha=0.55, zorder=0)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Virtual sensor reading (°C)")
    ax.set_title("Virtual sensor readings (4 sensors, AR(1) readout noise)"); _frame(ax); ax.legend(ncol=4, loc="best")
    fig.tight_layout(h_pad=1.6)
    thermal_png = _fig_b64(fig)
    # --- displacement ---
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True)
    ax = axes[0]
    ax.plot(t, res.drift["dx_um"], color="#0072B2", lw=2.0, label="x displacement")
    ax.plot(t, res.drift["dy_um"], color="#D55E00", lw=2.0, label="y displacement")
    ax.axvspan(hold_s, hold_e, color="#FDE7C3", alpha=0.55, zorder=0)
    ax.axvline(hold_s, color="#666666", lw=0.9, ls=":"); ax.axvline(hold_e, color="#666666", lw=0.9, ls=":")
    ax.set_ylabel("Lateral drift (µm)"); ax.set_title("Relative tip–sample displacement"); _frame(ax); ax.legend(loc="best")
    ax.text(0.015, 0.96, f"Hold window: {hold_s:.0f}–{hold_e:.0f} s (shaded)", transform=ax.transAxes, va="top", ha="left", fontsize=9.5, fontweight="bold", family="serif")
    ax = axes[1]
    ax.plot(t, res.drift["dz_nm"], color="#009E73", lw=2.0, label="z displacement")
    ax.axvspan(hold_s, hold_e, color="#FDE7C3", alpha=0.55, zorder=0)
    ax.axvline(hold_s, color="#666666", lw=0.9, ls=":"); ax.axvline(hold_e, color="#666666", lw=0.9, ls=":")
    ax.set_ylabel("Vertical drift (nm)"); ax.set_xlabel("Time (s)"); _frame(ax); ax.legend(loc="best")
    fig.tight_layout(h_pad=1.4)
    disp_png = _fig_b64(fig)
    # --- maps ---
    scan = res.scan
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))
    fov_x = scan.geometry.fov_x_um; fov_y = scan.geometry.fov_y_um
    ext = [0, fov_x, 0, fov_y]
    ref = scan.ref_nm; dist = scan.distorted_nm; diff = scan.difference_nm
    vmin, vmax = np.percentile(ref, [1, 99])
    for ax, arr, title, cmap, lim in [
        (axes[0], ref, "Reference height map", "viridis", (vmin, vmax)),
        (axes[1], dist, "Distorted scan (thermal drift applied)", "viridis", (vmin, vmax)),
        (axes[2], diff, "Difference: distorted − reference", "RdBu_r", None),
    ]:
        if lim is not None:
            im = ax.imshow(arr, origin="lower", extent=ext, cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation="nearest")
        else:
            m = float(np.percentile(np.abs(diff), 99)); m = max(m, 1e-6)
            im = ax.imshow(arr, origin="lower", extent=ext, cmap=cmap, vmin=-m, vmax=m, interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Height (nm)")
        ax.set_title(title); ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
        # scale bar: 1 µm
        ax.plot([0.25, 1.25], [0.22, 0.22], color="white", lw=3.0, solid_capstyle="butt")
        ax.text(0.75, 0.36, "1 µm", color="white", ha="center", fontsize=9.5, fontweight="bold", family="serif")
        _frame(ax, grid_axis=None)
    fig.tight_layout(w_pad=1.2)
    maps_png = _fig_b64(fig)
    return {"thermal": thermal_png, "displacement": disp_png, "maps": maps_png}


def run_simulate(payload: dict | None = None) -> dict:
    from thermal_drift import simulate

    p = _decode_payload(payload)
    t0 = time.perf_counter()
    base_model = _load_sim_json("model.json"); base_scan = _load_sim_json("scan.json")
    preset = str(p.get("programme", "nominal"))
    if preset not in ("nominal", "heldout", "custom"):
        raise ValueError("programme must be nominal, heldout or custom")
    ambient = _num(p, "ambient_C", 25.0, 15.0, 30.0, "Ambient temperature (C)")
    settle = _num(p, "settle_s", 240.0, 0.0, 3600.0, "Settle duration (s)")
    if preset == "custom":
        heat_rate = _num(p, "heating_rate_C_per_min", 3.0, 0.2, 30.0, "Heating rate (C/min)")
        hold_temp = _num(p, "hold_temperature_C", 37.0, ambient + 0.5, 120.0, "Hold temperature (C)")
        hold_dur = _num(p, "hold_duration_s", 300.0, 1.0, 7200.0, "Hold duration (s)")
        cool_rate = _num(p, "cooling_rate_C_per_min", 3.0, 0.2, 30.0, "Cooling rate (C/min)")
        prog = _build_waypoint_programme(ambient, hold_temp, heat_rate, hold_dur, cool_rate, settle)
        prog_label = "custom programme"
    else:
        prog = copy.deepcopy(_load_sim_json(f"programmes/{preset}.json"))
        # scale waypoints to chosen ambient if different from 25 C while preserving span
        base_min = min(w["temperature_C"] for w in prog["waypoints"])
        shift = ambient - base_min
        if abs(shift) > 1e-9:
            for w in prog["waypoints"]:
                w["temperature_C"] = float(w["temperature_C"]) + shift
        prog_label = "held-out programme" if preset == "heldout" else "nominal programme"
    # --- model parameter edits ---
    model = copy.deepcopy(base_model)
    c_stage = _num(p, "c_stage", float(model["nodes"][0]["capacitance_J_per_K"]), 1.0, 500.0, "Stage heat capacity")
    c_holder = _num(p, "c_holder", float(model["nodes"][1]["capacitance_J_per_K"]), 1.0, 500.0, "Holder heat capacity")
    c_scanner = _num(p, "c_scanner", float(model["nodes"][2]["capacitance_J_per_K"]), 0.2, 100.0, "Scanner heat capacity")
    g_sh = _num(p, "g_stage_holder", float(model["conductances_W_per_K"]["stage_holder"]), 0.01, 5.0, "Stage–holder conductance")
    noise_scale = _num(p, "noise_scale", 1.0, 0.0, 5.0, "Sensor noise scale")
    caps = {"stage": c_stage, "holder": c_holder, "scanner": c_scanner, "ambient": float(model["nodes"][3]["capacitance_J_per_K"])}
    for node in model["nodes"]:
        if node["id"] in caps:
            node["capacitance_J_per_K"] = caps[node["id"]]
    model["conductances_W_per_K"]["stage_holder"] = g_sh
    for ch in model["sensors"]["channels"]:
        ch["noise_sigma_C"] = float(ch["noise_sigma_C"]) * noise_scale
    # --- scan config for interactive preview ---
    scan = copy.deepcopy(base_scan)
    scan["grid"]["nx"] = 160; scan["grid"]["ny"] = 160
    scan["surface"]["extended_nx"] = 440; scan["surface"]["extended_ny"] = 440
    scan["name"] = "afm_triad_preview_160"
    res = simulate(model, prog, scan, label=prog_label)
    # comparator programme
    comp_preset = "heldout" if preset == "nominal" else "nominal"
    comp_prog = copy.deepcopy(_load_sim_json(f"programmes/{comp_preset}.json"))
    if abs(ambient - 25.0) > 1e-9:
        for w in comp_prog["waypoints"]:
            w["temperature_C"] = float(w["temperature_C"]) + (ambient - 25.0)
    res_cmp = simulate(model, comp_prog, scan, label=("held-out programme" if comp_preset == "heldout" else "nominal programme"))
    # comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, key, ylab in [(axes[0], "dx_um", "x displacement (µm)"), (axes[1], "dz_nm", "z displacement (nm)")]:
        ax.plot(res.time_s, res.drift[key], color="#0072B2", lw=2.1, label=f"Primary: {prog_label}")
        ax.plot(res_cmp.time_s, res_cmp.drift[key], color="#D55E00", lw=2.0, ls="--", label=f"Comparison: {res_cmp.label}")
        ax.set_xlabel("Time (s)"); ax.set_ylabel(ylab); _frame(ax); ax.legend(loc="best", fontsize=9.0)
    axes[0].set_title("Separate temperature-programme comparison")
    fig.tight_layout(w_pad=1.6)
    comp_png = _fig_b64(fig)
    plots = _sim_plots(res, prog, prog_label)
    plots["comparison"] = comp_png
    ds = res.summary["drift"]; ss = res.summary["scan"]; ts = res.summary["thermal"]
    summary = {
        "label": str(res.label),
        "programme": prog_label, "comparison_programme": str(res_cmp.label),
        "hold_start_s": float(ds.get("hold_start_s", _hold_phase(prog)[0])),
        "hold_end_s": float(ds.get("hold_end_s", _hold_phase(prog)[1])),
        "hold_duration_s": float(ds.get("hold_duration_s", 0.0)),
        "peak_abs_dx_um": float(ds["dx_peak_abs_um"]), "peak_abs_dy_um": float(ds["dy_peak_abs_um"]),
        "dx_change_during_hold_um": float(ds["dx_change_during_hold_um"]),
        "dy_change_during_hold_um": float(ds["dy_change_during_hold_um"]),
        "dz_change_during_hold_nm": float(ds["dz_change_during_hold_nm"]),
        "peak_abs_dz_nm": float(ds["dz_peak_abs_nm"]),
        "dx_rate_hold_start_um_per_s": float(ds["dx_rate_hold_start_um_per_s"]),
        "dz_rate_hold_start_nm_per_s": float(ds["dz_rate_hold_start_nm_per_s"]),
        "image_rmse_nm": float(ss["image_rmse_nm"]), "image_mae_nm": float(ss["image_mae_nm"]),
        "applied_mean_dx_um": float(ss["applied_mean_dx_um"]), "applied_mean_dz_nm": float(ss["applied_mean_dz_nm"]),
        "time_constants_s": [float(v) for v in ts.get("time_constants_s", [])],
        "T_holder_hold_start_C": float(ts.get("T_holder_hold_start_C", float("nan"))),
        "T_holder_hold_end_C": float(ts.get("T_holder_hold_end_C", float("nan"))),
        "comparison_peak_abs_dx_um": float(res_cmp.summary["drift"]["dx_peak_abs_um"]),
        "comparison_peak_abs_dz_nm": float(res_cmp.summary["drift"]["dz_peak_abs_nm"]),
        "status": "SYNTHETIC DIGITAL TWIN — assumed illustrative parameters, not calibrated to an instrument",
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    # exports
    timeseries_csv = _csv_text(
        ["time_s", "T_programme_C", "T_stage_C", "T_holder_C", "T_scanner_C", "T_ambient_C", "dx_um", "dy_um", "dz_nm"],
        [res.time_s, res.T_programme_C, res.T_nodes_C["stage"], res.T_nodes_C["holder"], res.T_nodes_C["scanner"],
         res.T_nodes_C["ambient"], res.drift["dx_um"], res.drift["dy_um"], res.drift["dz_nm"]])
    st = res.sensors["time_s"]
    sens_cols = ["time_s"] + [f"{ch['id']}_observed_C" for ch in res.sensors["channels"]] + [f"{ch['id']}_model_C" for ch in res.sensors["channels"]]
    sens_arrs = [st] + [ch["temperature_observed_C"] for ch in res.sensors["channels"]] + [ch["temperature_model_C"] for ch in res.sensors["channels"]]
    sensors_csv = _csv_text(sens_cols, sens_arrs)
    cmp_csv = _csv_text(["time_s", "dx_um", "dz_nm"], [res_cmp.time_s, res_cmp.drift["dx_um"], res_cmp.drift["dz_um"]])
    report = _make_report(
        "SIMULATE", "Thermal Drift Digital Twin — scientific execution report",
        f"Module 01 · Challenge 2.10 · programme: {prog_label} · comparison programme: {res_cmp.label}",
        [
            ("Input and model configuration", "<ul>" + "".join(f"<li>{_html_esc(x)}</li>" for x in [
                f"Primary programme: {prog_label}; waypoints: {prog.get('waypoints')}",
                f"Ambient temperature: {ambient:g} °C; model: four-node coupled RC network with illustrative assumed parameters",
                f"Heat capacities: stage {c_stage:g}, holder {c_holder:g}, scanner {c_scanner:g}, ambient {float(model['nodes'][3]['capacitance_J_per_K']):g} J/K",
                f"Stage–holder conductance: {g_sh:g} W/K; sensor noise scale: {noise_scale:g}×",
                "Raster preview: 160×160 trace-only scan over 4×4 µm² (full standalone project: 256×256)",
            ]) + "</ul>"),
            ("Primary results (actual engine output)", _html_table(["Metric", "Value"], [
                ["Peak |dx|", f"{summary['peak_abs_dx_um']:.4f} µm"], ["Peak |dy|", f"{summary['peak_abs_dy_um']:.4f} µm"],
                ["Peak |dz|", f"{summary['peak_abs_dz_nm']:.2f} nm"], ["Hold window", f"{summary['hold_start_s']:.0f}–{summary['hold_end_s']:.0f} s"],
                ["Δx during hold", f"{summary['dx_change_during_hold_um']:+.4f} µm"], ["Δy during hold", f"{summary['dy_change_during_hold_um']:+.4f} µm"],
                ["Δz during hold", f"{summary['dz_change_during_hold_nm']:+.2f} nm"], ["dx/dt at hold start", f"{summary['dx_rate_hold_start_um_per_s']*1000:.3f} nm/s"],
                ["dz/dt at hold start", f"{summary['dz_rate_hold_start_nm_per_s']:.3f} nm/s"], ["Raster image RMSE", f"{summary['image_rmse_nm']:.2f} nm"],
                ["Raster image MAE", f"{summary['image_mae_nm']:.2f} nm"], ["Thermal time constants", ", ".join(f"{v:.2f}" for v in summary['time_constants_s']) + " s"],
                ["Comparison programme", f"{summary['comparison_programme']}: peak |dx| {summary['comparison_peak_abs_dx_um']:.4f} µm, peak |dz| {summary['comparison_peak_abs_dz_nm']:.2f} nm"],
            ])),
            ("Scientific interpretation and limitations", "<ul>" + "".join(f"<li>{_html_esc(x)}</li>" for x in [
                "Drift continues during the constant-temperature hold because internal RC nodes have different finite time constants and are not in equilibrium when the programmed stage temperature reaches its plateau.",
                "All parameters are illustrative assumptions; no experimental calibration or real AFM dataset was used. Not a full AFM instrument model; trace-only raster with no feedback-loop dynamics.",
                "Numerical validation in the standalone project: matrix exponential vs independent DOP853 ODE, output-step invariance, zero excitation, long-time equilibrium, known synthetic injection/recovery, held-out programme; 27 automated tests passed.",
            ]) + "</ul>"),
        ],
        "Authoritative standalone evidence: challenge-2.10 (files/configs/results/figures/docs) and its A0 poster.",
    )
    files = {"simulation_timeseries.csv": timeseries_csv, "virtual_sensors.csv": sensors_csv,
             "comparison_programme_timeseries.csv": cmp_csv, "summary.json": json.dumps(summary, indent=1),
             "scientific_report.html": report}
    return {"ok": True, "module": "SIMULATE", "figures": plots, "summary": summary,
            "report_html": report, "report_filename": "AFM-TRIAD-SIMULATE-scientific-report.html",
            "export_zip_b64": _zip_b64(files), "export_filename": "AFM-TRIAD-SIMULATE-results.zip"}


# =====================================================================================
# MODULE 02 — ASSESS (Challenge 1.12 image quality)
# =====================================================================================
def _quality_config():
    sc = CONFIG_DIR / "quality" / "scoring.json"
    cal = json.loads((CONFIG_DIR / "quality" / "calibration.json").read_text(encoding="utf-8"))
    return str(sc), cal


def _assess_plot(F: np.ndarray, B: np.ndarray, score: float, title: str, scan_nm: float = 1000.0) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    ext = [0, scan_nm / 1000.0, 0, scan_nm / 1000.0]
    lim = tuple(np.percentile(np.concatenate([F.ravel(), B.ravel()]), [1, 99]))
    diff = F - B
    dlim = max(float(np.percentile(np.abs(diff), 99)), 1e-6)
    for ax, arr, name, cmap, lohi in [
        (axes[0], F, "Forward topography", "viridis", lim),
        (axes[1], B, "Backward topography", "viridis", lim),
        (axes[2], diff, "Forward − Backward difference", "RdBu_r", (-dlim, dlim)),
    ]:
        im = ax.imshow(arr, origin="lower", extent=ext, cmap=cmap, vmin=lohi[0], vmax=lohi[1], interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Height (nm)")
        ax.set_title(name); ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
        ax.plot([0.06, 0.31], [0.06, 0.06], color="white", lw=3.0)
        ax.text(0.185, 0.10, "250 nm", color="white", ha="center", fontsize=8.5, fontweight="bold")
        _frame(ax, grid_axis=None)
    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=1.2)
    return _fig_b64(fig)


def run_assess(payload: dict | None = None) -> dict:
    from afm_quality import assess_image, assess_pair, corrupt_pair
    from afm_quality.preprocessing import plane_detrend

    p = _decode_payload(payload)
    t0 = time.perf_counter()
    scoring_path, cal = _quality_config()
    source = str(p.get("source", "demo"))
    variant = str(p.get("demo_variant", "clean"))
    export_files: dict[str, str] = {}
    if source == "demo":
        z = np.load(DEMO_DIR / "assess_demo.npz")
        F = z["forward_nm"].astype(np.float64); B = z["backward_nm"].astype(np.float64)
        scan_nm = float(z["scan_size_nm"]); label = "Synthetic demo — not experimental data"
        filename = "synthetic_assess_demo"
        if variant != "clean":
            rng = np.random.default_rng(20261217)
            Fd = plane_detrend(F); Bd = plane_detrend(B)
            rq_ref = float(np.std(0.5 * (Fd + Bd)))
            if variant == "noise":
                F2, B2, info = corrupt_pair(Fd, Bd, "noise", 1.0, rq_ref, seed=20261217)
                desc = "Synthetic demo + Gaussian noise (alpha = 1.0 × Rq)"
            elif variant == "row_offsets":
                F2, B2, info = corrupt_pair(Fd, Bd, "row_offsets", 0.4, rq_ref, seed=20261217)
                desc = "Synthetic demo + row offsets (beta = 0.4 × Rq)"
            elif variant == "spikes":
                F2, B2, info = corrupt_pair(Fd, Bd, "spikes_density", 0.003, rq_ref, seed=20261217, amplitude_rq=8.0)
                desc = "Synthetic demo + spikes (density 0.003, amplitude 8 × Rq)"
            elif variant == "blur":
                F2, B2, info = corrupt_pair(Fd, Bd, "blur", 2.0, rq_ref)
                desc = "Synthetic demo + excessive smoothing (Gaussian sigma 2.0 px)"
            else:
                raise ValueError("Unknown synthetic demo variant.")
            F, B = F2, B2
            label = f"Synthetic demo ({desc}) — not real experimental data"
            filename = f"synthetic_assess_demo_{variant}"
        result = assess_pair(F, B, scoring_path=scoring_path, calibration=cal)
        unit = "nm"; scan_nm = 1000.0
    elif source == "nhf_upload":
        raw_b64 = str(p.get("file_base64", ""))
        if not raw_b64:
            raise ValueError("No file content was received. Choose a .nhf file or use the synthetic demo.")
        try:
            raw = base64.b64decode(raw_b64.split(",")[-1])
        except Exception:
            raise ValueError("Uploaded file content is not valid base64.")
        if len(raw) > 180 * 1024 * 1024:
            raise ValueError("File is larger than the 180 MB interactive upload limit. Use a smaller NHF file.")
        fname_in = str(p.get("filename", "upload.nhf"))
        if not fname_in.lower().endswith(".nhf"):
            raise ValueError("Unsupported input: ASSESS accepts Nanosurf .nhf files (Forward/Backward Topography).")
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".nhf")
        tmp.write(raw); tmp.close()
        try:
            from afm_quality import load_nhf_pair
            try:
                result = assess_image(tmp.name, scoring_path=scoring_path, calibration=cal)
                F, B, meta = load_nhf_pair(tmp.name)
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError(f"Could not read '{fname_in}' as a valid Nanosurf NHF image file with Forward/Backward Topography. No assessment was produced.") from exc
            scan_nm = 1000.0
            ra = meta.get("rect_axis_range")
            if isinstance(ra, (list, tuple)) and len(ra) >= 1:
                v = float(ra[0]); scan_nm = v * 1e9 if v < 1e-3 else v
            label = f"Uploaded NHF: {fname_in} (Topography in nm; {meta.get('shape')})"
            filename = Path(fname_in).stem
            export_files["nhf_metadata.json"] = json.dumps(meta, indent=1, default=str)
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass
    else:
        raise ValueError("source must be 'demo' or 'nhf_upload'.")
    result = json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    score = float(result["score"]); subs = {k: float(v) for k, v in result["subscores"].items()}
    feats = result["features"]
    keys_keep = ["genuine_detail_nm", "coh_mid_nm", "coh_coarse_nm", "noise_sigma_nm", "row_offset_excess_nm",
                 "col_offset_excess_nm", "spike_fraction", "n_spike_pixels", "ncc_mid", "ncc_coarse", "ncc_full_detrended",
                 "rms_T_mid_nm", "rms_H_mid_nm", "max_abs_h_sigma"]
    indicators = {k: float(feats[k]) for k in keys_keep if k in feats}
    plot_title = f"Quality score: {score:.1f} / 100 — {label}"
    png = _assess_plot(F, B, score, plot_title, scan_nm=scan_nm)
    summary = {"score": round(score, 2), "subscores": {k: round(v, 2) for k, v in subs.items()},
               "warnings": result.get("warnings", []), "source_label": label, "filename": filename,
               "status": "Synthetic software demonstration input — not experimental evidence" if source == "demo" else "User-supplied NHF file",
               "runtime_sec": round(time.perf_counter() - t0, 2), "supported_input": "Nanosurf .nhf with Forward/Backward Topography"}
    ind_rows = [[k, f"{v:.6g}"] for k, v in indicators.items()]
    sub_rows = [[k, f"{v:.2f}"] for k, v in subs.items()]
    report = _make_report(
        "ASSESS", "AFM Image Quality Assessment — scientific report",
        f"Module 02 · Challenge 1.12 · input: {label}",
        [
            ("Input and configuration", "<ul>" + "".join(f"<li>{_html_esc(x)}</li>" for x in [
                f"Input filename / source: {filename}",
                f"Status: {summary['status']}",
                "Scoring configuration: configs/quality/scoring.json (weights detail 0.40, noise 0.20, line 0.15, consistency 0.25 in geometric combination); calibration: cohort medians from 40 real silicon scans, anchor subscore 75 (no labels, no synthetic fitting).",
                "Preprocessing: Topography converted to nm; per-direction OLS plane removal; T=(F+B)/2, H=(F−B)/2; 12 px trim.",
            ]) + "</ul>"),
            ("Quality score and subscores (0–100)", _html_table(["Score / subscore", "Value"], [["Overall image-quality score", f"{summary['score']:.2f} / 100"]] + sub_rows)),
            ("Artifact and quality indicators", _html_table(["Indicator", "Value"], ind_rows)),
            ("Warnings", "<p>" + (_html_esc("; ".join(summary["warnings"])) if summary["warnings"] else "No warning flags raised.") + "</p>"),
            ("Baselines (same arrays)", _html_table(["Baseline", "Value"], [[k, f"{v:.6g}"] for k, v in (result.get("baselines") or {}).items()])),
            ("Interpretation and limitations", "<ul>" + "".join(f"<li>{_html_esc(x)}</li>" for x in [
                "The score rewards reproducible forward/backward surface detail and penalises noise, line artifacts and excessive smoothing; it is interpretable via four subscores.",
                "No verified real quality labels exist; filename/session groups are not ground truth. The score is not a verified tip-degradation detector and this interactive result is not an absolute experimental grade.",
                "Synthetic demo inputs are analytically generated and are not experimental evidence; real scientific evaluation used 40 official NHF scans and 1,480 controlled corruptions (challenge-1.12).",
            ]) + "</ul>"),
        ],
        "Authoritative standalone evidence: challenge-1.12 (engine/results/figures/docs) and its A0 poster.",
    )
    files = {"assessment_summary.json": json.dumps({"summary": summary, "indicators": indicators, "subscores": subs, "baselines": result.get("baselines", {}), "weights": result.get("weights", {})}, indent=1),
             "scientific_report.html": report}
    indicator_csv = _csv_text(["indicator", "value"], [np.array(list(indicators.keys()), dtype=object), np.array(list(indicators.values()), dtype=float)])
    files["quality_indicators.csv"] = indicator_csv
    files.update(export_files)
    return {"ok": True, "module": "ASSESS", "figures": {"topography": png}, "summary": summary,
            "indicators": indicators, "baselines": result.get("baselines", {}), "weights": result.get("weights", {}),
            "report_html": report, "report_filename": "AFM-TRIAD-ASSESS-scientific-report.html",
            "export_zip_b64": _zip_b64(files), "export_filename": "AFM-TRIAD-ASSESS-results.zip"}


# =====================================================================================
# MODULE 03 — RECONSTRUCT (Challenge 1.14 force curves)
# =====================================================================================
FRACTIONS = [0.5, 0.25, 0.1, 0.05]


@lru_cache(maxsize=1)
def _recon_demo_cache():
    from force_recon.models import fit_pca
    z = np.load(DEMO_DIR / "reconstruct_demo.npz")
    train = z["train_curves_nN"].astype(np.float64); test = z["test_curves_nN"].astype(np.float64)
    n_val = max(32, len(train) // 6)
    model_train, val = train[:-n_val], train[-n_val:]
    model = fit_pca(model_train, 16)
    return {"train": train, "test": test, "val": val, "model": model,
            "turn": int(z["turn_index"]), "samples": int(z["samples"]), "rate": float(z["sampling_rate_hz"]),
            "label": str(z["label"])}


def _hyper_for(model, Xval, mask):
    from force_recon.models import select_pca_hyperparams
    return select_pca_hyperparams(model, Xval, mask, [4, 8, 12, 16], [1e-6, 1e-4, 1e-2, 0.1])


def _recon_package(data: dict, test_curves: np.ndarray, curve_idx: int, fraction: float, mask_strategy: str, method: str,
                   turn: int, S: int, rate_hz: float, label: str, source: str, filename: str, runtime_sec: float,
                   data_title: str = "Synthetic demo curves") -> dict:
    from force_recon.models import reconstruct
    from force_recon.sampling import make_mask, retained_count
    from force_recon.metrics import curve_errors, physical_measurements

    if method not in METHOD_LAB or mask_strategy not in ("uniform", "importance"):
        raise ValueError("Unsupported reconstruction method or sampling mask.")
    if not 0 <= curve_idx < len(test_curves):
        raise ValueError(f"Curve index must be between 0 and {len(test_curves)-1}.")
    model, Xval = data["model"], data["val"]
    k = retained_count(S, fraction)
    curve = test_curves[curve_idx:curve_idx + 1]
    rows = []
    mask_info = None
    selected_pred = None
    for strat in ["uniform", "importance"]:
        mask = make_mask(S, k, strat, model["basis"])
        hp = _hyper_for(model, Xval, mask)
        for m in ["linear", "pchip", "cubic", "pca"]:
            if m == "pca":
                pred_sel = reconstruct("pca", curve, mask, model, hp["rank"], hp["ridge"])
                pred_all = reconstruct("pca", test_curves, mask, model, hp["rank"], hp["ridge"])
            else:
                pred_sel = reconstruct(m, curve, mask, model)
                pred_all = reconstruct(m, test_curves, mask, model)
            e_sel = curve_errors(pred_sel, curve, turn)
            e_all = curve_errors(pred_all, test_curves, turn)
            rows.append({
                "sampling": strat, "method": m, "fraction": fraction, "k_retained": int(len(mask)),
                "curve_rmse_nN": float(e_sel["rmse"][0]), "curve_mae_nN": float(e_sel["mae"][0]),
                "curve_nrmse_pct": float(e_sel["nrmse_pct"][0]),
                "orig_peak_nN": float(e_sel["orig_peak"][0]), "recon_peak_nN": float(e_sel["pred_peak"][0]),
                "peak_abs_err_nN": float(e_sel["peak_abs_err"][0]),
                "orig_adh_nN": float(e_sel["orig_adh"][0]), "recon_adh_nN": float(e_sel["pred_adh"][0]),
                "adh_abs_err_nN": float(e_sel["adh_abs_err"][0]),
                "pooled_rmse_nN": float(e_all["rmse"].mean()), "pooled_peak_mae_nN": float(e_all["peak_abs_err"].mean()),
                "pooled_adh_mae_nN": float(e_all["adh_abs_err"].mean()),
                "pca_rank": hp["rank"] if m == "pca" else "", "pca_ridge": hp["ridge"] if m == "pca" else "",
            })
            if strat == mask_strategy and m == method:
                selected_pred = pred_sel[0]; mask_info = mask
    sel_row = next(r for r in rows if r["sampling"] == mask_strategy and r["method"] == method)
    # ------------------------------------------------------------------ plots
    t = np.arange(S) / rate_hz * 1e6
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.plot(t, curve[0], color="black", lw=2.1, label="Original curve", zorder=5)
    ax.scatter(t[mask_info], curve[0][mask_info], s=26, facecolor=METHOD_COL[method], edgecolor="black", linewidth=0.6, zorder=6, label="Retained samples")
    ax.plot(t, selected_pred, color=METHOD_COL[method], lw=1.9, label=f"Reconstructed — {METHOD_LAB[method]}", zorder=4)
    ax.axvline(turn / (S - 1) * t[-1] if S > 1 else 0.0, color="#666666", lw=0.9, ls=":")
    ax.set_xlabel("Time within wave period (µs)"); ax.set_ylabel("Force (nN)")
    ax.set_title(f"Held-out curve {curve_idx} — {METHOD_LAB[method]}, {fraction*100:g}% retained, {mask_strategy} mask")
    _frame(ax); ax.legend(loc="best")
    ax.text(0.015, 0.96, f"RMSE {sel_row['curve_rmse_nN']:.3f} nN  |  |ΔPeak| {sel_row['peak_abs_err_nN']:.3f} nN  |  |ΔAdh| {sel_row['adh_abs_err_nN']:.3f} nN",
            transform=ax.transAxes, va="top", ha="left", fontsize=9.3, fontweight="bold", family="serif",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#BBBBBB", alpha=0.93, lw=0.7))
    fig.tight_layout()
    curve_png = _fig_b64(fig)
    # comparison bars at selected fraction/mask across methods
    comp = [r for r in rows if r["sampling"] == mask_strategy and abs(r["fraction"] - fraction) < 1e-12]
    methods = ["linear", "pchip", "cubic", "pca"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for ax, key, title in [(axes[0], "pooled_rmse_nN", "Curve RMSE (nN)"), (axes[1], "pooled_peak_mae_nN", "Peak-force MAE (nN)"), (axes[2], "pooled_adh_mae_nN", "Adhesion MAE (nN)")]:
        vals = [next(r[key] for r in comp if r["method"] == m) for m in methods]
        bars = ax.bar(range(4), vals, color=[METHOD_COL[m] for m in methods], edgecolor="black", lw=0.8, zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.06 if v > 0 else 0.001, f"{v:.3f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", family="serif", rotation=90)
        ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels([METHOD_LAB[m] for m in methods], rotation=12, ha="right")
        ax.set_title(title + "\n(all test curves, pooled mean)"); ax.set_ylim(min(vals) * 0.45, max(vals) * 4.5); _frame(ax)
    fig.suptitle(f"Method comparison at {fraction*100:g}% retained samples — {mask_strategy} mask", fontsize=12.5, fontweight="bold", y=1.04)
    fig.tight_layout()
    comp_png = _fig_b64(fig)
    # data size table across fractions
    raw_bytes = None
    size_rows = []
    pca_model_bytes_cache = {}
    for f in [1.0] + FRACTIONS:
        kf = S if f >= 1.0 else retained_count(S, f)
        # bytes per curve per scan: raw int16 = 2 bytes/sample; demo source count = len(test_curves) for relative comparison
        retained = len(test_curves) * kf * 2
        raw = len(test_curves) * S * 2
        size_rows.append({"fraction": f, "k_retained": kf, "retained_pct": round(100.0 * kf / S, 2),
                          "estimated_payload_reduction_pct": round(100.0 * (1 - kf / S), 2),
                          "n_test_curves_in_demo": len(test_curves), "retained_bytes_estimate": int(retained), "raw_bytes_estimate": int(raw),
                          "note": "estimated int16 payload for the curves evaluated in this session"})
    # exports
    test_meta = {"label": label, "source": source, "filename": filename, "curve_index": curve_idx, "samples": S,
                 "sampling_fraction": fraction, "retained_samples": int(len(mask_info)), "mask": mask_strategy,
                 "method": method, "selected_metrics": {k: v for k, v in sel_row.items() if not isinstance(v, (np.floating, np.integer))},
                 "status": "Synthetic demo — not experimental data" if source == "demo" else "User-supplied NHF file"}
    curve_csv = _csv_text(["sample_index", "time_us", "original_nN", "reconstructed_nN", "retained_flag"],
                          [np.arange(S), t, curve[0], selected_pred, np.isin(np.arange(S), mask_info).astype(float)])
    rows_df_csv = io.StringIO(); 
    if rows:
        flat_cols = list(rows[0].keys())
        wcsv = csv.DictWriter(rows_df_csv, fieldnames=flat_cols); wcsv.writeheader(); wcsv.writerows(rows)
    report = _make_report(
        "RECONSTRUCT", "Undersampled Force-Curve Reconstruction — scientific report",
        f"Module 03 · Challenge 1.14 · input: {label} · curve {curve_idx} · {fraction*100:g}% retained · {mask_strategy} mask · {METHOD_LAB[method]}",
        [
            ("Session and configuration", "<ul>" + "".join(f"<li>{_html_esc(x)}</li>" for x in [
                f"Source: {source} ({filename}); total curve samples S={S}; closest-approach turn sample={turn}; sampling rate={rate_hz:.0f} Hz",
                f"Retained fraction target {fraction*100:g}% → k={int(sel_row['k_retained'])} samples; sampling mask={mask_strategy}; method={METHOD_LAB[method]}",
                f"Selected curve index {curve_idx} of {len(test_curves)} held-out test curves in this session" + (f"; PCA rank={sel_row['pca_rank']}, ridge={sel_row['pca_ridge']} selected on internal training-validation curves only" if method == "pca" else ""),
                "Force = amplitude-corrected WaveMode interaction × deflection sensitivity × spring constant (reported in nN from stored file calibration). Peak force = max on approach through closest approach; adhesion magnitude = −min on retract.",
            ]) + "</ul>"),
            ("Selected curve results", _html_table(["Metric", "Value"], [
                ["Curve RMSE", f"{sel_row['curve_rmse_nN']:.4f} nN"], ["Curve MAE", f"{sel_row['curve_mae_nN']:.4f} nN"],
                ["nRMSE (% of range)", f"{sel_row['curve_nrmse_pct']:.3f} %"], ["Original peak force", f"{sel_row['orig_peak_nN']:.4f} nN"],
                ["Reconstructed peak force", f"{sel_row['recon_peak_nN']:.4f} nN"], ["|ΔPeak force|", f"{sel_row['peak_abs_err_nN']:.4f} nN"],
                ["Original adhesion magnitude", f"{sel_row['orig_adh_nN']:.4f} nN"], ["Reconstructed adhesion magnitude", f"{sel_row['recon_adh_nN']:.4f} nN"],
                ["|ΔAdhesion magnitude|", f"{sel_row['adh_abs_err_nN']:.4f} nN"],
            ])),
            ("Method comparison on this session's held-out curves (pooled means, nN)", _html_table(
                ["Method", "Curve RMSE", "Peak MAE", "Adhesion MAE"], [[str(r["method"]).upper(), f"{r['pooled_rmse_nN']:.4f}", f"{r['pooled_peak_mae_nN']:.4f}", f"{r['pooled_adh_mae_nN']:.4f}"] for r in comp])),
            ("Estimated data-size comparison (raw int16 curve payload for curves in this session)", _html_table(
                ["Retained target", "k", "Retained fraction", "Payload reduction", "Retained bytes", "Raw bytes"],
                [[f"{r['fraction']*100:g}%", r["k_retained"], f"{r['retained_pct']:.2f}%", f"{r['estimated_payload_reduction_pct']:.2f}%", r["retained_bytes_estimate"], r["raw_bytes_estimate"]] for r in size_rows])),
            ("Interpretation and limitations", "<ul>" + "".join(f"<li>{_html_esc(x)}</li>" for x in [
                "Low-rank PCA uses a training-only basis and predicts from retained samples only; importance masks are derived only from the training basis and k, with endpoints anchored.",
                "Offline subsampling only: no instrument acquisition-time reduction was tested or claimed.",
                "Synthetic demo inputs are analytical and not experimental data; uploaded-NHF interactive mode samples a small training subset and later test region, so its numbers are demonstration outputs, not the full grouped study.",
                "Full standalone study (all 9 official files, 73,728 held-out curves per condition, grouped row-band hold-out) is reported in challenge-1.14 and its A0 poster.",
            ]) + "</ul>"),
        ],
        "Authoritative standalone evidence: challenge-1.14 (engine/results/figures/docs) and its A0 poster.",
    )
    files = {"reconstructed_curve.csv": curve_csv, "all_methods_comparison.csv": rows_df_csv.getvalue(),
             "data_size_estimate.csv": _csv_text(list(size_rows[0].keys()), [np.array([r[k] for r in size_rows], dtype=object) for k in size_rows[0].keys()]),
             "session_summary.json": json.dumps({"session": test_meta, "method_comparison": rows, "data_size": size_rows}, indent=1, default=str),
             "scientific_report.html": report}
    return {"figures": {"curve": curve_png, "comparison": comp_png},
            "report_html": report, "report_filename": "AFM-TRIAD-RECONSTRUCT-scientific-report.html",
            "selected": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sel_row.items()},
            "selected_curve": {"index": curve_idx, "rmse_nN": round(sel_row["curve_rmse_nN"], 4), "mae_nN": round(sel_row["curve_mae_nN"], 4),
                               "nrmse_pct": round(sel_row["curve_nrmse_pct"], 3), "peak_abs_err_nN": round(sel_row["peak_abs_err_nN"], 4),
                               "adh_abs_err_nN": round(sel_row["adh_abs_err_nN"], 4)},
            "comparison": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in comp],
            "data_size": size_rows, "meta": test_meta,
            "export_zip_b64": _zip_b64(files), "export_filename": "AFM-TRIAD-RECONSTRUCT-results.zip"}


def run_reconstruct(payload: dict | None = None) -> dict:
    from force_recon.models import fit_pca
    p = _decode_payload(payload)
    t0 = time.perf_counter()
    source = str(p.get("source", "demo"))
    try:
        fraction = float(p.get("fraction", 0.1))
        curve_idx = int(p.get("curve_index", 0))
    except Exception:
        raise ValueError("Sampling fraction and curve index must be valid numbers.")
    if fraction not in FRACTIONS:
        raise ValueError("Sampling fraction must be one of 0.5, 0.25, 0.1 or 0.05 (50%, 25%, 10%, 5%).")
    mask_strategy = str(p.get("mask", "uniform")); method = str(p.get("method", "pca"))
    if source == "demo":
        c = _recon_demo_cache()
        n_test = len(c["test"])
        if not 0 <= curve_idx < n_test:
            raise ValueError(f"curve_index must be between 0 and {n_test-1} for the synthetic demo.")
        out = _recon_package({"model": c["model"], "val": c["val"]}, c["test"], curve_idx, fraction, mask_strategy, method,
                             c["turn"], c["samples"], c["rate"], c["label"], "demo", "synthetic_reconstruct_demo.npz",
                             round(time.perf_counter() - t0, 2))
        out.update({"ok": True, "module": "RECONSTRUCT", "demo_n_test_curves": n_test})
        return out
    elif source == "nhf_upload":
        raw_b64 = str(p.get("file_base64", ""))
        if not raw_b64:
            raise ValueError("No file content was received. Choose a .nhf file or use the synthetic demo.")
        try:
            raw = base64.b64decode(raw_b64.split(",")[-1])
        except Exception:
            raise ValueError("Uploaded file content is not valid base64.")
        if len(raw) > 180 * 1024 * 1024:
            raise ValueError("File is larger than the 180 MB interactive upload limit. For the full study use challenge-1.14/run.py on the complete authorized dataset.")
        fname_in = str(p.get("filename", "upload.nhf"))
        if not fname_in.lower().endswith(".nhf"):
            raise ValueError("Unsupported input: RECONSTRUCT accepts Nanosurf WaveMode NMA .nhf files.")
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".nhf"); tmp.write(raw); tmp.close()
        try:
            from afm_nhf_io import open_nma
            try:
                _f = open_nma(tmp.name)
            except Exception as exc:
                raise ValueError(f"Could not open '{fname_in}' as a valid Nanosurf WaveMode NMA NHF file. No reconstruction was produced.") from exc
            with _f as f:
                m = f.meta
                S = int(m.samples); turn = int(m.turn_index); scans = list(m.scans); scan = "Forward" if "Forward" in scans else scans[0]
                n_avail = int(m.n_points)
                n_train = min(2048, max(256, n_avail // 8)); n_train = (n_train // 64) * 64
                n_train = min(n_train, n_avail - 64)
                if n_train < 128:
                    raise ValueError("This NHF file has too few force curves for interactive training.")
                chunks = min(32, max(2, n_train // 128))
                per = n_train // chunks
                idx = np.linspace(0, n_avail - per - 1, chunks).astype(int)
                blocks = [f.block(int(i), int(i) + per, scan)["force"] * 1e9 for i in idx]
                train_all = np.vstack(blocks); train_all = train_all[: (len(train_all) // 64) * 64]
                if len(train_all) < 128:
                    raise ValueError("Could not read enough training curves from this NHF file.")
                nval = max(32, len(train_all) // 8)
                model = fit_pca(train_all[:-nval], 16); val = train_all[-nval:]
                # held-out test region: use curves from the final tenth of the scan that were not used for training
                region_start = max(int(train_all.shape[0]) + 4096, int(n_avail * 0.90))
                max_test = min(48, n_avail - region_start)
                if max_test <= 1:
                    region_start = max(0, n_avail - 48); max_test = min(48, n_avail - region_start)
                test = f.block(region_start, region_start + max_test, scan)["force"] * 1e9
                test = np.asarray(test, dtype=np.float64)
                if not 0 <= curve_idx < len(test):
                    raise ValueError(f"curve_index must be between 0 and {len(test)-1} for this uploaded file.")
                label = f"Uploaded NHF: {fname_in} — {scan} scan, {S} samples, {chunks} training chunks ({len(train_all)} training curves)"
                out = _recon_package({"model": model, "val": val}, test, curve_idx, fraction, mask_strategy, method, turn, S,
                                     float(m.sampling_rate_hz), label, "nhf_upload", fname_in, round(time.perf_counter() - t0, 2))
                out.update({"ok": True, "module": "RECONSTRUCT", "demo_n_test_curves": len(test)})
                return out
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass
    else:
        raise ValueError("source must be 'demo' or 'nhf_upload'.")
