"""Figures for the README / report. python -m drifttwin.figures"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import correct as C
from . import scan
from .evaluate import FRAME, PX_NM, calibrate
from .instrument import load_config, simulate
from .observe import observe
from .programme import Programme
from .studies import repeat_cycles

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"; OUT = ROOT / "outputs"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_COLOR = {"twin": S[0], "offset": S[1], "linear": S[2], "sensreg": S[3], "lagreg": S[4], "heathist": S[5],
                "none": "#9a9a9a", "twin_open": "#6b6b6b", "heathist_w": S[6]}
LABEL = {"heathist": "Heater history", "twin": "Twin (KF)", "offset": "Offset tracking", "linear": "Linear extrap.",
         "sensreg": "Sensor regr.", "lagreg": "Lagged sensor regr.", "none": "No correction",
         "twin_open": "Twin, sensors only", "heathist_w": "Heater history, noise-weighted"}
BLUES = LinearSegmentedColormap.from_list("b", ["#eaf2fc", "#257de0", "#0b3a73"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
                     "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight"})


def _cal():
    return calibrate(load_config(), seed=1)


def thermal_response(cal, name="B_fast_short", seed=105):
    """Internal states, sensor readings, X/Y/Z drift for a held-out programme (heat / hold / cool)."""
    prog = Programme.load(name); run = simulate(prog, load_config(), seed=seed)
    obs = observe(run, sensors=cal.sensors, fix_every_s=FRAME, seed=seed)
    kf = C.kalman(obs, cal.twin, return_states=True, **cal.kf)
    c, X = kf
    tm = run.t / 60
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 9.2), sharex=True)
    a = ax[0]
    a.plot(tm, run.setpoint, color=INK2, lw=1, ls="--", label="setpoint")
    for i, (nm, lab) in enumerate([("H", "heater"), ("S", "sample"), ("B2", "holder"), ("G1", "stage"),
                                   ("P", "head/scanner (hidden)"), ("K", "cantilever (hidden)")]):
        a.plot(tm, run.node(nm), color=S[i], label=lab)
    a.set_ylabel("true temperature (C)"); a.legend(ncol=4, fontsize=7, loc="upper right")
    a.set_title(f"Held-out programme {name}: virtual instrument (truth)", loc="left", fontsize=9, color=INK)
    a = ax[1]
    for i, (nm, y) in enumerate([("H", obs.H)] + list(obs.sensors.items())):
        a.plot(tm, y - y[0], color=S[i], lw=1.2, label=f"sensor {nm}")
    a.plot(tm, X[5] , color=S[4], ls=":", lw=1.5, label="twin estimate: head (hidden)")
    a.plot(tm, X[3] - X[4], color=S[6], ls=":", lw=1.5, label="twin: frame near-far gradient")
    a.set_ylabel("rise (K)"); a.legend(ncol=3, fontsize=7, loc="upper right")
    a.set_title("Four virtual holder sensors (lag, noise, 0.01/0.1 K resolution) and hidden states the twin infers",
                loc="left", fontsize=9, color=INK)
    for j, axis in enumerate("xyz"):
        a = ax[2] if j < 2 else ax[3]
        a.plot(tm, run.d[j], color=S[j * 2], label=f"true {axis}")
        dH = obs.H - obs.H[0]
        pred = cal.twin.drift(cal.twin.simulate(dH), dH)[j]
        a.plot(tm, pred, color=S[j * 2], ls="--", lw=1.2, label=f"twin open-loop {axis}")
        if obs.fix_idx.size:
            a.plot(tm[obs.fix_idx], obs.fix[j], "o", ms=3, color=S[j * 2], mfc="white")
    ax[2].set_ylabel("lateral drift (nm)"); ax[2].legend(ncol=2, fontsize=7)
    ax[3].set_ylabel("vertical drift (nm)"); ax[3].legend(ncol=2, fontsize=7); ax[3].set_xlabel("time (min)")
    ax[2].set_title("Relative tip-sample displacement; circles = one position fix per frame", loc="left",
                    fontsize=9, color=INK)
    for a in ax:
        _shade(a, prog)
    fig.savefig(FIG / "fig1_thermal_response.png"); plt.close(fig)
    return run, obs, kf


def _shade(a, prog):
    kt, _, labels = prog.knots()
    for i, lab in enumerate(labels):
        if lab == "hold":
            a.axvspan(kt[i] / 60, kt[i + 1] / 60, color="#f3f3f3", zorder=0, lw=0)


MORPH = []


def images(cal):
    """Reference vs distorted vs corrected height maps; second programme with a different heating rate."""
    sample = scan.Sample(); ras = scan.Raster()
    ref = scan.reference(sample, ras)
    panels = []
    for name, rate in [("fast", 10.0), ("slow", 2.0)]:
        prog = Programme.simple(setpoint_C=60, rate_C_per_min=rate, hold_min=30, name=name)
        run = simulate(prog, load_config(), seed=21)
        kt, _, lab = prog.knots(); t0 = int(kt[lab.index("hold")])
        obs = observe(run, sensors=cal.sensors, fix_every_s=FRAME, fix_start_s=t0 % FRAME or FRAME, seed=21)
        d = run.d
        raw = scan.render(sample, ras, t0, run.t, d - d[:, [t0]], gain=run.gain, seed=1)
        c = C.kalman(obs, cal.twin, **cal.kf)
        res = d - c
        # causal rendering: true displacement, correction held per line as issued at the line start
        cor = scan.render(sample, ras, t0, run.t, d - (d[:, [t0]] - c[:, [t0]]), gain=run.gain, seed=1, cmd=c)
        cor_abs = scan.render(sample, ras, t0, run.t, d, gain=run.gain, seed=1, cmd=c)
        for lab, img in [("uncorrected", raw), ("twin, re-centred", cor), ("twin, absolute", cor_abs)]:
            for lev, f in [("plane", scan.plane_level), ("line", scan.flatten)]:
                m = scan.morphology(f(img), sample, ras)
                MORPH.append(dict(rate_C_per_min=rate, image=lab, levelling=lev, **m,
                                  step_height_global_nm=scan.step_height(f(img))))
        panels.append((name, rate, raw, cor))
    fig, ax = plt.subplots(2, 4, figsize=(11.5, 5.8))
    ext = [0, 5, 0, 5]
    kw = dict(cmap="afmhot", origin="lower", extent=ext, vmin=-6, vmax=26)
    ax[0, 0].imshow(ref, **kw); ax[0, 0].set_title("reference", fontsize=9)
    ax[1, 0].axis("off")
    ax[1, 0].text(0, 0.98, "Frame starts when the setpoint\nis reached (60 C): 256 lines,\n1 s each. Columns 3-4 are\nline-flattened.\n\n"
                  f"Pillar height (true {scan.step_height(ref):.0f} nm) with\nplane levelling only:", fontsize=8,
                  va="top", transform=ax[1, 0].transAxes, color=INK)
    y = 0.36
    for r, (name, rate, raw, cor) in enumerate(panels):
        pr = scan.plane_level(raw); fr = scan.flatten(raw); pc = scan.plane_level(cor)
        lim = np.percentile(np.abs(pr), 99)
        ax[r, 1].imshow(pr, cmap="afmhot", origin="lower", extent=ext, vmin=-lim, vmax=lim)
        ax[r, 1].set_title(f"{rate:g} C/min raw: z drift {np.ptp(np.median(raw, 1)):.0f} nm", fontsize=9)
        ax[r, 2].imshow(fr, **kw); ax[r, 2].set_title(f"{rate:g} C/min: uncorrected", fontsize=9)
        ax[r, 3].imshow(scan.flatten(cor), **kw)
        ax[r, 3].set_title(f"{rate:g} C/min: twin-corrected", fontsize=9)
        ax[1, 0].text(0, y, f"{rate:g} C/min: {scan.step_height(pr):.0f} nm uncorrected,\n"
                      f"    {scan.step_height(pc):.1f} nm twin-corrected", fontsize=8, transform=ax[1, 0].transAxes)
        y -= 0.2
    for a in ax.flat:
        a.grid(False); a.set_xticks([0, 2.5, 5]); a.set_yticks([0, 2.5, 5])
    for a in ax[:, 1:].flat:
        for g in np.arange(0.75, 5, 1.0):
            a.axvline(g, color="#2bd1ff", lw=0.4, alpha=0.6); a.axhline(g, color="#2bd1ff", lw=0.4, alpha=0.6)
    for g in np.arange(0.75, 5, 1.0):
        ax[0, 0].axvline(g, color="#2bd1ff", lw=0.4, alpha=0.6); ax[0, 0].axhline(g, color="#2bd1ff", lw=0.4, alpha=0.6)
    fig.suptitle("Thermal drift distorts a single 5 um scan. Frames are re-centred on their first line (shape view, not "
                 "absolute position); cyan = true pillar centres", x=0.01,
                 ha="left", fontsize=10, color=INK)
    fig.savefig(FIG / "fig2_images.png"); plt.close(fig)


def correction_summary():
    df = pd.read_csv(OUT / "correction_results.csv")
    df = df[df.set == "pre-declared"]
    order = ["none", "offset", "linear", "sensreg", "lagreg", "heathist", "heathist_w", "twin"]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.6), sharey=True)
    for a, regime, title in [(ax[0], "realtime", "Line-by-line correction"),
                             (ax[1], "frame_ahead", "Frame planned at its start (no updates)")]:
        sub = df[df.regime == regime]
        ms = [m for m in order if m in sub.method.unique()]
        for i, m in enumerate(ms):
            v = sub[sub.method == m].lat_rms.values
            a.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(v)), v, s=9,
                      color=METHOD_COLOR[m], alpha=0.7, lw=0)
            a.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=INK, lw=2)
            a.text(i + 0.33, np.median(v), f"{np.median(v):.0f}", ha="left", va="center", fontsize=8, color=INK,
                   bbox=dict(fc="white", ec="none", pad=0.6))
        a.set_xticks(range(len(ms))); a.set_xticklabels([LABEL[m].replace(" ", "\n", 1) for m in ms], fontsize=7)
        a.set_yscale("log"); a.axhline(PX_NM, color=INK2, ls="--", lw=0.8)
        a.set_xlim(-0.5, len(ms) - 0.2)
        a.text(len(ms) - 0.5, PX_NM * 1.08, "1 pixel", fontsize=7, color=INK2, ha="right")
        a.set_title(title, loc="left", fontsize=9, color=INK)
    ax[0].set_ylabel("lateral residual drift, RMS (nm)")
    n = df[["instrument", "programme"]].drop_duplicates().shape[0]
    fig.suptitle(f"Held-out programmes B-E x 12 instruments ({n} runs; bar = median). Heater history: comparator "
                 "added after external audit", x=0.01, ha="left", fontsize=10)
    fig.savefig(FIG / "fig3_correction.png"); plt.close(fig)


def uncertainty(cal, kf, run, obs):
    """Frame-ahead forecast with calibrated 95% band, x axis, over a ramp-and-hold."""
    kfp = C.kalman(obs, cal.twin, plan_every=FRAME, plan_len=FRAME, **cal.kf)
    t = run.t / 60
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 2.8))
    sd = kfp["plan_sd"][0] * cal.sd_scale[0]
    m = (t > 5) & (t < 45)
    ax.fill_between(t[m], (kfp["plan"][0] - 1.96 * sd)[m], (kfp["plan"][0] + 1.96 * sd)[m], color=S[0], alpha=0.18,
                    lw=0, label="twin 95% band (calibrated on run A)")
    ax.plot(t[m], kfp["plan"][0][m], color=S[0], lw=1.4, label="twin frame-ahead forecast")
    ax.plot(t[m], run.d[0][m], color=INK, lw=1.0, label="true x drift")
    lin = np.zeros_like(run.d[0])
    for k0 in range(0, len(t), FRAME):
        j = np.searchsorted(obs.fix_idx, k0, side="right") - 1
        if j >= 1:
            tf = obs.t[obs.fix_idx]
            v = (obs.fix[0, j] - obs.fix[0, j - 1]) / (tf[j] - tf[j - 1])
            lin[k0:k0 + FRAME] = obs.fix[0, j] + v * (run.t[k0:k0 + FRAME] - tf[j])
    ax.plot(t[m], lin[m], color=S[2], lw=1.2, ls="--", label="linear extrapolation")
    for k0 in range(0, len(t), FRAME):
        if 5 < t[k0] < 45:
            ax.axvline(t[k0], color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("time (min)"); ax.set_ylabel("x drift (nm)"); ax.legend(fontsize=7, ncol=2)
    ax.set_title("Each frame is planned at its start (vertical lines); the twin forecasts through the ramp",
                 loc="left", fontsize=9)
    fig.savefig(FIG / "fig4_forecast_band.png"); plt.close(fig)


def sweep():
    sw = pd.read_csv(OUT / "rate_hold_sweep.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for a, col, title, fmt in [(ax[0], "warp_at_setpoint", "In-frame distortion of a frame\nstarted at the setpoint (nm)", "{:.0f}"),
                               (ax[1], "first_good_frame_min", "Wait after setpoint until a frame\ndistorts < 1 px (min)", "{:.0f}"),
                               (ax[2], "speed_end_hold", "Lateral drift speed at the\nend of the hold (nm/min)", "{:.1f}")]:
        p = sw.pivot(index="hold", columns="rate", values=col)
        im = a.imshow(p.values, cmap=BLUES, aspect="auto", origin="lower")
        a.set_xticks(range(p.shape[1])); a.set_xticklabels([f"{c:g}" for c in p.columns])
        a.set_yticks(range(p.shape[0])); a.set_yticklabels([f"{c:g}" for c in p.index])
        a.set_xlabel("heating rate (C/min)"); a.set_ylabel("hold (min)"); a.grid(False)
        vmax = np.nanmax(p.values)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                v = p.values[i, j]
                a.text(j, i, "-" if np.isnan(v) else fmt.format(v), ha="center", va="center", fontsize=7,
                       color="white" if v > 0.6 * vmax else INK)
        a.set_title(title, loc="left", fontsize=8.5)
    fig.suptitle("Second-run study: heating rate and hold duration (25 -> 60 C, virtual instrument, no correction)",
                 x=0.01, y=1.06, ha="left", fontsize=10)
    fig.savefig(FIG / "fig5_rate_hold.png"); plt.close(fig)
    # drift traces for different rates
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.0))
    for i, r in enumerate([1, 2, 5, 10, 20]):
        prog = Programme.simple(setpoint_C=60, rate_C_per_min=r, hold_min=40)
        run = simulate(prog, load_config(), seed=5)
        kt, _, lab = prog.knots(); hs = kt[lab.index("hold")]
        tt = (run.t - hs) / 60
        ax[0].plot(tt, np.hypot(*run.d[:2]), color=S[i], label=f"{r} C/min")
        ax[1].plot(tt, run.d[2] / 1000, color=S[i])
    for a in ax:
        a.axvline(0, color=INK2, lw=0.8, ls="--"); a.set_xlabel("time from reaching 60 C (min)"); a.set_xlim(-40, 75)
    ax[0].set_ylabel("lateral displacement (nm)"); ax[1].set_ylabel("z displacement (um)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("Lateral drift keeps going after the setpoint", loc="left", fontsize=9)
    ax[1].set_title("Z overshoots then relaxes as the frame warms", loc="left", fontsize=9)
    fig.savefig(FIG / "fig6_rate_traces.png"); plt.close(fig)


def placement():
    pl = pd.read_csv(OUT / "sensor_placement.csv")
    agg = pl.groupby(["sensors", "n_extra"])[["twin", "sensreg"]].median().reset_index()
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 3.2))
    for n in range(4):
        sub = agg[agg.n_extra == n].sort_values("twin")
        x = n + np.linspace(-0.3, 0.3, len(sub)) if len(sub) > 1 else np.array([n])
        ax.scatter(x, sub.twin, color=S[0], s=14, label="twin" if n == 0 else None, zorder=3)
        ax.scatter(x, sub.sensreg, color=S[3], s=14, marker="s", label="sensor regression" if n == 0 else None, zorder=3)
        b = sub.iloc[0]
        ax.annotate("best: H+" + b.sensors if n else "", (x[0], b.twin), xytext=(-4, -4), textcoords="offset points",
                    fontsize=7, ha="right", va="top", color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(["heater only", "+1 sensor", "+2 sensors", "+3 sensors"])
    ax.set_yscale("log"); ax.set_ylabel("lateral residual RMS (nm)")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.yaxis.set_major_locator(FixedLocator([3, 5, 10, 20, 50, 100])); ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_ylim(3, 120); ax.set_xlim(-0.6, 3.5)
    ax.legend(fontsize=7)
    ax.set_title("Sensor placement: every subset of 6 candidate holder positions (median over instruments, programmes B, E)",
                 loc="left", fontsize=8.5)
    fig.savefig(FIG / "fig7_placement.png"); plt.close(fig)


def repeat():
    res, starts = repeat_cycles()
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0), sharex=True)
    r = res[0]
    for j, axis in enumerate("xyz"):
        for c in range(3):
            ax[j].plot(r["t"] / 60, r["cycles"][c][j], color=S[c], label=f"cycle {c + 1}")
            ax[j].plot(r["t"] / 60, r["pred"][c][j], color=S[c], ls="--", lw=1)
        ax[j].set_title(f"{axis} (solid true, dashed twin open loop)", loc="left", fontsize=9)
        ax[j].set_xlabel("time from cycle start (min)")
    ax[0].set_ylabel("drift since cycle start (nm)"); ax[0].legend(fontsize=7)
    fig.suptitle("Repeat cycles (programme D): same direction and time course; cycle 1 differs by thermal history",
                 x=0.01, y=1.05, ha="left", fontsize=10)
    fig.savefig(FIG / "fig8_repeat_cycles.png"); plt.close(fig)
    out = []
    for r in res:
        for j, axis in enumerate("xyz"):
            cy = np.array([c[j] for c in r["cycles"]]); pr = np.array([c[j] for c in r["pred"]])
            out.append(dict(seed=r["seed"], axis=axis,
                            corr_c2_c3=float(np.corrcoef(cy[1], cy[2])[0, 1]),
                            rms_c2_minus_c3=float(np.sqrt(np.mean((cy[1] - cy[2]) ** 2))),
                            rms_c1_minus_c3=float(np.sqrt(np.mean((cy[0] - cy[2]) ** 2))),
                            amplitude=float(np.ptp(cy[2])),
                            twin_rms_err=float(np.sqrt(np.mean((cy - pr) ** 2)))))
    pd.DataFrame(out).to_csv(OUT / "repeat_cycles.csv", index=False)


def network(cal):
    """Interpretable twin: identified RC network with time constants."""
    tw = cal.twin
    pos = {"H": (0, 0), "S": (1, 0.8), "B": (1, -0.6), "G": (2.2, -0.6), "FN": (3.3, 0.4), "FF": (3.3, -1.4),
           "P": (4.4, -0.5), "K": (2.6, 1.3)}
    from .twin import CONV_PRIOR, C_PRIOR, G_PRIOR, LINKS, NODES
    m = np.exp(tw.logmult)
    fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.axis("off")
    for j, (a, b) in enumerate(LINKS):
        g = G_PRIOR[(a, b)] * m[j]
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.plot([x1, x2], [y1, y2], color=INK2, lw=0.6 + 2.5 * np.tanh(g / 0.2), zorder=1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, f"{g * 1000:.0f}", fontsize=6.5, color=INK2, ha="center",
                bbox=dict(fc="white", ec="none", pad=0.5))
    names = {"H": "heater\n(input)", "S": "sample", "B": "holder", "G": "stage", "FN": "frame\nnear", "FF": "frame\nfar",
             "P": "head/\nscanner", "K": "cantilever"}
    for k, (x, y) in pos.items():
        ax.scatter([x], [y], s=1500, color=S[0] if k != "H" else S[1], zorder=2, alpha=0.9)
        tau = "" if k == "H" else f"\n{C_PRIOR[k] / (CONV_PRIOR[k] * m[len(LINKS) + NODES.index(k)]) / 60:.0f} min"
        ax.text(x, y, names[k], ha="center", va="center", fontsize=7, color="white", zorder=3)
    tc = tw.time_constants_min()
    ax.set_title("Identified twin: 7 thermal states (link labels = conductance, mW/K). Modal time constants: "
                 + ", ".join(f"{x:.1f}" if x >= 1 else f"{x * 60:.0f} s" for x in tc) + " min",
                 loc="left", fontsize=8)
    fig.savefig(FIG / "fig0_twin_network.png"); plt.close(fig)


def reference_frequency():
    """Centrepiece: shape passes vs on-target passes as test-time references get sparser."""
    rf = pd.read_csv(OUT / "reference_frequency_summary.csv")
    rf = rf[rf.set == "pre-declared"]
    lab = {0: "none", 8: "every 8th", 4: "every 4th", 2: "every 2nd", 1: "every frame"}
    order = [0, 8, 4, 2, 1]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for a, sig in zip(ax, (3.0, 10.0)):
        sub = rf[rf.fix_sigma == sig]
        x = np.arange(len(order)); w = 0.27
        for i, m in enumerate(["heathist", "heathist_w", "twin"]):
            col = METHOD_COLOR[m]
            r = sub[sub.method == m].set_index("ref_every").loc[order]
            on = 100 * r.on_target_ok / r.n_frames
            a.bar(x + (i - 1) * w, on, w * 0.9, color=col, label=f"{LABEL[m]}: on target < 1 px")
            for xi, v in zip(x + (i - 1) * w, on):
                a.text(xi, v + 1, f"{v:.0f}", ha="center", fontsize=6.5, color=INK)
        a.set_xticks(x); a.set_xticklabels([lab[o] for o in order]); a.set_ylim(0, 108); a.grid(axis="x", visible=False)
        a.set_xlabel("position reference (re-scan) during the test run")
        a.set_title(f"Reference noise {sig:g} nm per axis", loc="left", fontsize=9)
    ax[0].set_ylabel("frames passing (%)"); h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08), frameon=False)
    n = int(rf.n_frames.iloc[0])
    shp = rf[(rf.method == "heathist")].shape_ok.sum() / rf[(rf.method == "heathist")].n_frames.sum() * 100
    fig.suptitle(f"How many references keep the scan on target? {n} frames, line updates, 1 px = 19.5 nm.\n"
                 f"Shape (heater history) stays < 1 px in {shp:.0f}% of frames whatever the schedule. "
                 "Point references with Gaussian noise; re-scan time not charged (measured strips: Fig. 11)", x=0.01, y=1.07, ha="left", fontsize=9)
    fig.savefig(FIG / "fig9_reference_frequency.png"); fig.savefig(FIG / "fig9_reference_frequency.svg"); plt.close(fig)


def target_example(cal):
    """Nominal programme B: per-frame shape and on-target error, heater history without and with fixes."""
    prog = Programme.load("B_fast_short"); run = simulate(prog, load_config(), seed=100)
    from .evaluate import _at_line, frame_quality
    d = _at_line(run); out = {}
    for n in (0, 1):
        obs = observe(run, sensors=cal.sensors, fix_every_s=FRAME if n else None, seed=100)
        e = d - C.with_ztrack(cal.heathist.forecast(obs, fixes=bool(n)), obs)
        out[n] = pd.DataFrame(frame_quality(e, prog, run.t))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.0), sharey=True)
    for a, n, title in [(ax[0], 0, "No position references after calibration"), (ax[1], 1, "One reference per frame")]:
        f = out[n]; tm = f.frame_start / 60
        a.plot(tm, f.shape_nm, "o-", color=S[2], ms=4, label="shape (re-centred distortion)")
        a.plot(tm, f.on_target_nm, "s-", color=S[1], ms=4, label="on target (max line error)")
        a.axhline(PX_NM, color=INK2, ls="--", lw=0.8); a.set_yscale("log"); a.set_xlabel("frame start (min)")
        a.set_title(f"{title}: {int(f.shape_ok.sum())}/{len(f)} straight, {int(f.on_target_ok.sum())}/{len(f)} on target",
                    loc="left", fontsize=8.5)
        _shade(a, prog)
    ax[0].set_ylabel("nm (dashed: 1 pixel)"); ax[0].legend(fontsize=7)
    fig.suptitle("Programme B, nominal instrument, heater-history model", x=0.01, y=1.04, ha="left", fontsize=10)
    fig.savefig(FIG / "fig10_target_vs_shape.png"); plt.close(fig)


def strips_figure():
    """Measured references: on-target frames and confident wrong frames per strip policy."""
    from . import scan, strips as ST
    sf = pd.read_csv(OUT / "strip_frames.csv"); sf = sf[sf.set == "pre-declared"]
    order = ["no_reference", "selected_every_frame", "selected_every_4th", "selected_every_frame_reset",
             "guarded_random_every_frame", "random_every_frame", "weak_every_frame"]
    names = {"no_reference": "no reference", "selected_every_frame": "selected strip,\nevery frame",
             "selected_every_4th": "selected,\nevery 4th", "selected_every_frame_reset": "selected,\nfull reset",
             "guarded_random_every_frame": "random +\nguard", "random_every_frame": "random,\nno guard",
             "weak_every_frame": "weakest,\nno guard"}
    fig = plt.figure(figsize=(11.5, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 2.6, 0.05])
    a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1])
    smp = scan.Sample(); ras = scan.Raster(); T = ST.template(smp, ras); px = ras.size_nm / ras.pixels
    a0.imshow(T, cmap="afmhot", origin="lower", extent=[0, 5, 0, 5], vmin=-6, vmax=26)
    nom = sf[sf.instrument == -1].groupby("policy").strip_r0.first()
    for pol, col, lab in [("selected_every_frame", "#00b894", "selected"), ("weak_every_frame", "#ec4647", "weakest"),
                          ("random_every_frame", "#f2a600", "random")]:
        r0 = nom.get(pol)
        if pd.notna(r0):
            y0 = r0 * px / 1000
            a0.axhspan(y0, y0 + ST.STRIP_ROWS * px / 1000, color=col, alpha=0.75, lw=0)
            a0.text(0.1, y0 + 0.1, lab, color="black", fontsize=7, va="bottom", bbox=dict(fc="white", ec=col, lw=1, pad=1.2))
    a0.set_title("Template (nominal instrument):\n8-line reference strips", loc="left", fontsize=8.5)
    a0.grid(False); a0.set_xticks([0, 2.5, 5]); a0.set_yticks([0, 2.5, 5])
    g = sf.groupby("policy")
    x = np.arange(len(order)); n = g.size()
    on = np.array([100 * (g.get_group(p).on_target_nm < PX_NM).mean() for p in order])
    wrong = np.array([100 * ((g.get_group(p).verified) & (g.get_group(p).on_target_nm >= PX_NM)).mean() for p in order])
    a1.bar(x - 0.2, on, 0.38, color="#008a17", label="on target < 1 px")
    a1.bar(x + 0.2, wrong, 0.38, color="#ec4647", label="off target after an accepted update")
    for xi, v, w_ in zip(x, on, wrong):
        a1.text(xi - 0.2, v + 1, f"{v:.0f}", ha="center", fontsize=7); a1.text(xi + 0.2, w_ + 1, f"{w_:.0f}", ha="center", fontsize=7)
    a1.set_xticks(x); a1.set_xticklabels([names[p] for p in order], fontsize=7.5); a1.set_ylim(0, 108)
    a1.set_ylabel("frames (%)"); a1.set_ylim(0, 122); a1.set_yticks([0, 20, 40, 60, 80, 100]); a1.grid(axis="x", visible=False); a1.legend(fontsize=7.5, loc="upper right", frameon=False)
    a1.set_title(f"Measured references (8 s re-scan, registered to the template), {int(n.iloc[0])}-{int(n.max())} frames per policy, "
                 "heater history", loc="left", fontsize=8.5)
    fig.savefig(FIG / "fig11_reference_strips.png"); plt.close(fig)


def temperature_figure():
    """Worst hidden-sample-temperature case for the twin, against the calibrated sample map."""
    from .evaluate import TESTS, EXTRA, calibrate as _calib
    from .instrument import perturb_config
    tp = pd.read_csv(OUT / "hidden_temperature.csv")
    w = tp.loc[tp.twin_S_rmse_K.idxmax()]
    inst, name = int(w.instrument), w.programme
    cfg = load_config() if inst < 0 else perturb_config(load_config(), inst)
    cal = _calib(cfg, seed=1 + max(inst, 0) * 10)
    ti = (TESTS + EXTRA).index(name); s = 100 + 7 * ti + 1000 * max(inst, 0)
    run = simulate(Programme.load(name), cfg, seed=s)
    obs = observe(run, sensors=cal.sensors, fix_every_s=FRAME, seed=s)
    st = C.kalman(obs, cal.twin, return_states=True, **cal.kf)[1]
    iS = run.nodes.index("S"); tS = run.T[iS] - run.T[iS, 0]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    tm = run.t / 60
    ax.plot(tm, obs.H - obs.H[0], color="#c8371e", lw=1.2, label="heater reading (rise)")
    ax.plot(tm, tS, color=INK, lw=2.2, label="true sample (hidden)")
    ax.plot(tm, st[0], color=S[0], lw=1.4, ls="--", label=f"twin state (RMSE {w.twin_S_rmse_K:.1f} K)")
    ax.plot(tm, cal.sample_T.predict(obs.H), color="#008a17", lw=1.4, label=f"sample map, calibrated with a temporary thermometer (RMSE {w.map_S_rmse_K:.2f} K)")
    ax.set_xlabel("time (min)"); ax.set_ylabel("temperature rise (K)")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    lbl = "nominal" if inst < 0 else f"perturbed instrument {inst}"
    ax.set_title(f"Worst case for the twin's hidden sample temperature: {lbl}, programme {name.split('_')[0]}", loc="left", fontsize=9)
    fig.savefig(FIG / "fig12_sample_temperature.png"); plt.close(fig)


def make_all():
    FIG.mkdir(exist_ok=True)
    cal = _cal()
    network(cal)
    run, obs, kf = thermal_response(cal)
    uncertainty(cal, kf, run, obs)
    images(cal)
    import pandas as pd
    pd.DataFrame(MORPH).to_csv(OUT / "morphology.csv", index=False)
    if (OUT / "correction_results.csv").exists():
        correction_summary()
    if (OUT / "rate_hold_sweep.csv").exists():
        sweep()
    if (OUT / "sensor_placement.csv").exists():
        placement()
    repeat()
    if (OUT / "reference_frequency_summary.csv").exists():
        reference_frequency()
    target_example(cal)
    if (OUT / "strip_frames.csv").exists():
        strips_figure()
    if (OUT / "hidden_temperature.csv").exists():
        temperature_figure()


if __name__ == "__main__":
    make_all()
