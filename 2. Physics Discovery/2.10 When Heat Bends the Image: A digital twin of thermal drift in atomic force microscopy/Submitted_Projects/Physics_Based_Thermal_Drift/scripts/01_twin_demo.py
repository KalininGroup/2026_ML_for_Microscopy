"""Minimum demonstration of the digital twin (challenge requirements).

* thermal states, heater power, virtual sensor readings, X/Y/Z drift (programme A)
* reference vs distorted height maps at characteristic moments
* held-out programmes B, C, D (heating rate / hold / repeated cycles) and parameter sweeps
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afmtwin import plotstyle as ps  # noqa: E402
from afmtwin.programme import heat_hold_cool, standard_programmes  # noqa: E402
from afmtwin.scan import ScanConfig, acquire, line_level, make_reference, reference_view  # noqa: E402
from afmtwin.truth import DEFAULT_SENSORS, NODES, run_truth  # noqa: E402

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
ps.apply()
P = standard_programmes()


def fig_thermal_sensors_drift(run, tag):
    t = run.t / 60
    fig, axs = plt.subplots(4, 1, figsize=(7.2, 8.6), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.2, 1, 1, 1.4]))
    ax = axs[0]
    ps.shade_programme(ax, run.programme)
    ax.plot(t, run.programme.setpoint(run.t), color=ps.NEUTRAL, ls="--", lw=1.2, label="setpoint")
    for j, n in enumerate(NODES):
        ax.plot(t, run.T[:, j], color=ps.SERIES[j], label=n)
    ax.set_ylabel("ΔT above ambient (K)")
    ax.set_title(f"Programme {run.programme.name}: internal thermal states (5-node RC network)")
    ax.legend(ncol=3, fontsize=7.5, loc="center right")
    ax2 = axs[1]
    ps.shade_programme(ax2, run.programme)
    ax2.plot(t, run.P, color=ps.SERIES[7])
    ax2.set_ylabel("heater power (W)")
    ax2.set_title("PI-controlled heater (saturates at 10 W; cooling is passive)")
    ax3 = axs[2]
    ps.shade_programme(ax3, run.programme)
    st = run.sensors["t"] / 60
    for k, s in enumerate(DEFAULT_SENSORS):
        ax3.plot(st, run.sensors[s.name], color=ps.SERIES[k], lw=0.9, label=s.name)
    ax3.set_ylabel("sensor reading (K)")
    ax3.set_title("Virtual holder sensors (lag + bias + noise + 0.01 K quantisation, 1 Hz)")
    ax3.legend(ncol=1, fontsize=7, loc="center right")
    # inset: zoom on noise
    ins = ax3.inset_axes([0.6, 0.15, 0.16, 0.42])
    m = (st > 40) & (st < 41)
    for k, s in enumerate(DEFAULT_SENSORS):
        ins.plot(st[m], run.sensors[s.name][m], color=ps.SERIES[k], lw=0.8)
    ins.set_title("1-min zoom", fontsize=7); ins.tick_params(labelsize=6)
    ax4 = axs[3]
    ps.shade_programme(ax4, run.programme)
    for k, a in enumerate("xyz"):
        ax4.plot(t, run.drift[:, k] - (0 if a != "z" else 0), color=ps.AXIS_COLORS[a], label=f"{a.upper()} drift")
    ax4.set_ylabel("tip–sample displacement (nm)")
    ax4.set_xlabel("time (min)")
    ax4.set_title("Relative X/Y/Z drift (shaded: constant-temperature hold)")
    ax4.legend(ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / f"fig01_twin_states_sensors_drift_{tag}.png")
    plt.close(fig)


def fig_drift_decomposition(run, tag):
    t = run.t / 60
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.0), sharex=True)
    names = ["expansion", "bending", "clamp", "creep", "ou"]
    labels = ["thermal expansion", "gradient bending", "clamp backlash", "linear creep", "stochastic (OU)"]
    for k, a in enumerate("xyz"):
        ax = axs[k]
        ps.shade_programme(ax, run.programme)
        for i, (n, lab) in enumerate(zip(names, labels)):
            y = run.parts[n][:, k]
            if np.abs(y).max() < 1e-9:
                continue
            ax.plot(t, y, color=ps.SERIES[i + 3 if i < 5 else 0], lw=1.2, label=lab)
        ax.plot(t, run.drift[:, k], color=ps.TEXT, lw=1.0, label="total")
        ax.set_title(f"{a.upper()}: drift components"); ax.set_xlabel("time (min)")
        if k == 0:
            ax.set_ylabel("nm")
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / f"fig02_drift_components_{tag}.png"); plt.close(fig)


def fig_images(run, cfg, ref, origin, tag, moments):
    """Reference vs distorted frames at named moments (frame start times in s)."""
    rng = np.random.default_rng(3)
    n = len(moments)
    fig, axs = plt.subplots(2, n + 1, figsize=(2.35 * (n + 1), 5.0))
    refimg = reference_view(ref, origin, cfg)
    vmin, vmax = np.percentile(refimg, [1, 99.7])
    ext = [0, cfg.size_nm, cfg.size_nm, 0]
    axs[0, 0].imshow(refimg, vmin=vmin, vmax=vmax, extent=ext)
    axs[0, 0].set_title("reference (no drift)")
    axs[1, 0].axis("off")
    axs[1, 0].text(0.0, 0.5, "top: raw height\n(Z drift adds an offset\nand ramps along lines)\n\n"
                   "bottom: line-levelled\n(lateral distortion only)\n\nwhite cross: a fixed\nsample feature",
                   fontsize=8, va="center", transform=axs[1, 0].transAxes)
    # track a feature: the highest particle in the reference field
    iy, ix = np.unravel_index(np.argmax(refimg), refimg.shape)
    fx, fy = (ix + 0.5) * cfg.px_nm, (iy + 0.5) * cfg.px_nm
    axs[0, 0].plot(fx, fy, "+", color="white", ms=9, mew=1.5)
    for c, (label, t0) in enumerate(moments, start=1):
        z, tp, d = acquire(ref, origin, cfg, run.drift_at, t0, rng)
        ax = axs[0, c]
        ax.imshow(z, extent=ext, cmap="afmhot")
        ax.set_title(f"{label}\nt={t0/60:.0f}–{(t0+cfg.frame_time)/60:.0f} min", fontsize=8)
        ax2 = axs[1, c]
        ll = line_level(z)
        ax2.imshow(ll, extent=ext, vmin=np.percentile(ll, 1), vmax=np.percentile(ll, 99.7))
        dd = d.reshape(-1, 3)
        ax2.set_xlabel(f"ΔX={np.ptp(dd[:,0]):.0f} nm, ΔY={np.ptp(dd[:,1]):.0f} nm\nΔZ={np.ptp(dd[:,2]):.0f} nm within frame", fontsize=7)
        for a in (ax, ax2):
            a.plot(fx, fy, "+", color="white", ms=9, mew=1.5)
    for a in axs.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    axs[0, 0].set_ylabel(f"{cfg.size_nm/1000:.0f} µm field, {cfg.n_px}² px,\n{cfg.frame_time:.0f} s/frame")
    fig.suptitle(f"How drift distorts a single AFM scan (programme {run.programme.name})", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / f"fig03_reference_vs_distorted_{tag}.png"); plt.close(fig)


def fig_programmes(runs):
    fig, axs = plt.subplots(4, 1, figsize=(7.2, 8.4), sharex=True)
    for i, (k, r) in enumerate(runs.items()):
        c = ps.SERIES[i]
        axs[0].plot(r.t / 60, r.programme.setpoint(r.t), color=c, label=r.programme.name)
        for a in range(3):
            axs[a + 1].plot(r.t / 60, r.drift[:, a], color=c)
    axs[0].set_ylabel("setpoint ΔT (K)"); axs[0].legend(fontsize=7.5)
    axs[0].set_title("Programme A (calibration) vs held-out programmes B, C, D")
    for a, ax in zip("xyz", axs[1:]):
        ax.set_ylabel(f"{a.upper()} drift (nm)")
    axs[-1].set_xlabel("time (min)")
    fig.tight_layout(); fig.savefig(FIG / "fig04_programmes_drift.png"); plt.close(fig)


def sweeps(cfg):
    """Heating rate and hold duration sweeps: worst in-frame distortion and settling."""
    out = {"rate": [], "hold": []}
    for rate in [0.5, 1, 2, 4, 8, 16]:
        r = run_truth(heat_hold_cool(f"r{rate}", 40, rate, 30, 4, 5, 30), seed=11)
        h0, h1 = r.programme.hold_windows[0]
        W = int(cfg.frame_time)  # 1-s grid -> displacement accumulated over one frame
        dd = r.drift[W:] - r.drift[:-W]
        lat = np.hypot(dd[:, 0], dd[:, 1]); tz = r.t[:-W]
        upto = tz <= h1 - W            # heating + hold only (cooling is identical in all runs)
        inhold = (tz >= h0) & upto
        bad = np.where(inhold & (lat > 2 * cfg.px_nm))[0]   # > 2 px lateral shift per frame
        settle = (tz[bad[-1]] - h0) / 60 if len(bad) else 0.0
        out["rate"].append(dict(rate=rate, max_lat_shift_per_frame_nm=float(lat[upto].max()),
                                max_z_shift_per_frame_nm=float(np.abs(dd[upto, 2]).max()),
                                settle_min_after_hold_start=float(settle),
                                heater_saturated=bool(r.P.max() >= 9.99)))
    for hold in [5, 15, 30, 60, 120]:
        r = run_truth(heat_hold_cool(f"h{hold}", 40, 4, hold, 4, 5, 60), seed=11)
        h0, h1 = r.programme.hold_windows[0]
        i1 = np.searchsorted(r.t, h1)
        # residual drift that remains 60 min after the end of cooling
        iend = len(r.t) - 1
        out["hold"].append(dict(hold_min=hold, drift_at_hold_end_nm=r.drift[i1].round(1).tolist(),
                                residual_after_cooling_nm=r.drift[iend].round(1).tolist(),
                                frame_T_at_hold_end_K=float(r.T[i1, 3]), head_T_at_hold_end_K=float(r.T[i1, 4])))
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    R = out["rate"]
    rates = [d["rate"] for d in R]
    axs[0].plot(rates, [d["max_lat_shift_per_frame_nm"] for d in R], "o-", color=ps.SERIES[0], label="max lateral shift within one frame")
    axs[0].set_xscale("log"); axs[0].set_xlabel("heating rate (K/min)"); axs[0].set_ylabel("nm per 128 s frame")
    axs[0].set_title("Faster ramps -> stronger in-frame distortion")
    for d in R:
        if d["heater_saturated"]:
            axs[0].annotate("heater\nsaturated", (d["rate"], d["max_lat_shift_per_frame_nm"]), fontsize=7,
                            xytext=(-38, -4), textcoords="offset points", color=ps.TEXT2)
    axs[1].plot(rates, [d["settle_min_after_hold_start"] for d in R], "o-", color=ps.SERIES[1])
    axs[1].set_xscale("log"); axs[1].set_xlabel("heating rate (K/min)")
    axs[1].set_ylabel("min after hold start")
    axs[1].set_title("Hold time until lateral shift < 2 px/frame")
    fig.tight_layout(); fig.savefig(FIG / "fig05_heating_rate_sweep.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for i, hold in enumerate([5, 30, 120]):
        r = run_truth(heat_hold_cool(f"h{hold}", 40, 4, hold, 4, 5, 60), seed=11)
        for k, a in enumerate("xy"):
            ax.plot(r.t / 60, r.drift[:, k], color=ps.SERIES[i], ls="-" if a == "x" else ":",
                    label=f"hold {hold} min, {a.upper()}")
    ax.set_xlabel("time (min)"); ax.set_ylabel("lateral drift (nm)")
    ax.set_title("Hold duration: longer holds let slow modes (head, frame) evolve; X relaxes back, Y keeps growing")
    ax.legend(ncol=3, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig06_hold_duration_sweep.png"); plt.close(fig)
    return out


def fig_cycles(rC):
    """Repeated cycle: overlay cycle 1 vs cycle 2 aligned at ramp start."""
    prog = rC.programme
    starts = [prog.t_knots[1], prog.t_knots[5]]
    L = prog.t_knots[5] - prog.t_knots[1]
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.9))
    out = {}
    for k, a in enumerate("xyz"):
        segs = []
        for ci, s0 in enumerate(starts):
            m = (rC.t >= s0) & (rC.t < s0 + L)
            y = rC.drift[m, k]
            segs.append(y)
            axs[k].plot((rC.t[m] - s0) / 60, y - y[0], color=ps.SERIES[ci], label=f"cycle {ci+1}")
        n = min(len(s) for s in segs)
        d1 = segs[0][:n] - segs[0][0]; d2 = segs[1][:n] - segs[1][0]
        out[a] = dict(rms_difference_nm=float(np.sqrt(np.mean((d1 - d2) ** 2))),
                      peak_nm=float(np.abs(d1).max()))
        axs[k].set_title(f"{a.upper()}: cycle-to-cycle RMS diff {out[a]['rms_difference_nm']:.1f} nm")
        axs[k].set_xlabel("time since ramp start (min)")
    axs[0].set_ylabel("drift change since ramp start (nm)"); axs[0].legend()
    fig.tight_layout(); fig.savefig(FIG / "fig07_repeated_cycles.png"); plt.close(fig)
    return out


def main():
    cfg = ScanConfig()
    ref, origin = make_reference(cfg, 7)
    runs = {k: run_truth(p, seed=s) for (k, p), s in zip(P.items(), [1, 2, 3, 4])}
    fig_thermal_sensors_drift(runs["A"], "A")
    fig_thermal_sensors_drift(runs["B"], "B")
    fig_drift_decomposition(runs["A"], "A")
    pA = P["A"]
    moments = [("heating ramp", pA.t_knots[1] + 120), ("hold start", pA.hold_windows[0][0]),
               ("hold +20 min", pA.hold_windows[0][0] + 1200), ("cooling", pA.hold_windows[0][1] + 120)]
    fig_images(runs["A"], cfg, ref, origin, "A", moments)
    pD = P["D"]
    fig_images(runs["D"], cfg, ref, origin, "D",
               [("fast ramp", pD.t_knots[1] + 60), ("hold start", pD.hold_windows[0][0]),
                ("hold +10 min", pD.hold_windows[0][0] + 600), ("cooling", pD.hold_windows[0][1] + 120)])
    fig_programmes(runs)
    sw = sweeps(cfg)
    cyc = fig_cycles(runs["C"])
    json.dump(dict(sweeps=sw, cycles=cyc, programmes={k: p.describe() for k, p in P.items()}),
              open(RES / "01_twin_demo.json", "w"), indent=2)
    print(json.dumps(cyc, indent=1)); print(json.dumps(sw["rate"], indent=1))


if __name__ == "__main__":
    main()
