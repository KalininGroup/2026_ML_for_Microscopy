"""Task 3 figures (Owner D). Writes PNGs to figures/task3/ (gitignored).

Plot 1  figures/task3/qmc_solver_strain_temp.png
  (a) pinned windows [start, reset] for k = 0, 1, 2: CT-QMC #2 (no strain, 11.6 K), IPT eps = 4..10
      at theta 1.04/1.06 (w0/w1 0.8, 11.6 K), CT-QMC #3 (0.15 % strain) and, if runs/ exists, the two
      6 K IPT sweeps next to their shipped 11.6 K cascades, with missing fillings and reset brackets.
  (b) qmc_baseline_check(): QMC #2 scored through the kit's Baseline against all 86 IPT cascades.
Plot 2  figures/task3/ppc_real_vs_ipt.png
  posterior-predictive check for the 4 main panels: real STM map on the fitted pinned axes next to the
  rendered best-fit IPT cascade (both through B's prepare_real), B's pinned windows and resets overlaid,
  plus the J1 energy-window ablation (delta theta per mask, top-1 change marked).
Plot 3  figures/task3/verdicts_consistency_offgrid.png
  (theta, eps) summary: free -> pinned arrows, blind verdicts, post-hoc author angles (separate strip),
  Oh 86 -> 92 extended-grid shift (if runs/offgrid_hf exists), and Wong intra- vs cross-device |dtheta|.

Plot 1 numbers come from ch_team.realdata at run time. Plots 2-3 read docs/d_task3_live.json, written by
scripts/task3_live.py (C's infer_diagnostics); nothing is typed in by hand.
Run:  ./.venv/bin/python scripts/task3_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from ch_team import realdata as rd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "task3"
THR = 4.0
NU_MAX = 3.0                       # intervals k = 0, 1, 2 only; k = 3 is censored on the IPT grid
RUNS_6K = (("th1.06_eps6_T6", "th1.06_xi10_eps6", "θ 1.06°, ε 6, w0/w1 0.8"),
           ("th1.06_w0.7_eps4_T6", "th1.06_w0.7_xi10_eps4", "θ 1.06°, ε 4, w0/w1 0.7"))
EXPECTED_NU = np.round(np.arange(0, 3.8001, 0.1), 2)

# validated palette (dataviz reference, light mode): categorical orange / aqua / violet pass all-pairs
# CVD and normal-vision checks; contrast < 3:1 for orange/aqua is relieved by direct row labels.
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_QMC, C_IPT, C_STRAIN, C_6K = INK, "#f47230", "#00b894", "#6a4ce2"
W0W1_RAMP = {0.7: "#84b9f3", 0.8: "#257de0", 0.9: "#0f4a96"}    # sequential blue: w0/w1 is ordinal

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "figure.dpi": 110})


def _windows(nu, w, A):
    """Raw pinned windows (fragments kept) whose centre lies in nu < NU_MAX."""
    return [x for x in rd.pinned_windows(nu, w, A, thr=THR) if 0.5 * (x["start"] + x["reset"]) < NU_MAX]


def _reset_brackets(nu, w, A):
    """(last pinned nu, first unpinned nu) at every pinned -> unpinned step; the true reset lies inside."""
    sel = np.abs(w) <= 60
    pin = np.abs(w[sel][np.argmax(A[:, sel], axis=1)]) < THR
    return [(float(nu[i]), float(nu[i + 1])) for i in range(len(nu) - 1) if pin[i] and not pin[i + 1]]


def _rows():
    """Rows of panel (a), top to bottom: dict(label, windows, color, style, extra)."""
    rows = []
    nu, w, A = rd._load_qmc_file(rd.QMC_REF)
    pos = nu >= 0
    rows.append(dict(label="CT-QMC #2  ·  no strain, 11.6 K", wins=_windows(nu[pos], w, A[pos]),
                     color=C_QMC, group="qmc"))
    for e in rd.EPS_GRID:
        for t in rd.THETAS:
            rows.append(dict(label=f"IPT  ε = {e}" if t == rd.THETAS[0] else None, theta=t,
                             wins=_windows(*rd._ipt(f"th{t}_xi10_eps{e}")), color=C_IPT, group="ipt",
                             eps=e))
    nu, w, A = rd._load_qmc_file(rd.STRAIN_REF)
    pos = nu >= 0
    rows.append(dict(label="CT-QMC #3  ·  0.15 % strain, 11.6 K", wins=_windows(nu[pos], w, A[pos]),
                     color=C_STRAIN, group="strain"))

    have_runs = all((ROOT / "runs" / d).is_dir() for d, _, _ in RUNS_6K)
    if have_runs:
        from cascade_hunters._pseudoexp import TheoryCascade
        for d, shipped, desc in RUNS_6K:
            t11 = rd._ipt(shipped)
            t6 = TheoryCascade.load(str(ROOT / "runs" / d))
            A6 = t6.Af + t6.Ac
            missing = [float(x) for x in EXPECTED_NU if x not in set(np.round(t6.nu, 2)) and x < NU_MAX]
            rows.append(dict(label=f"IPT 11.6 K  ·  {desc}", wins=_windows(*t11), color=C_IPT, group="pair"))
            rows.append(dict(label=f"IPT 6 K  ·  {desc}", wins=_windows(t6.nu, t6.w, A6), color=C_6K,
                             group="6k", missing=missing,
                             brackets=[b for b in _reset_brackets(t6.nu, t6.w, A6) if b[0] < NU_MAX]))
    return rows, have_runs


def panel_a(ax, bias):
    rows, have_runs = _rows()
    # y positions: IPT theta pairs share one labelled slot; groups separated by a gap
    y, ys, labels, prev = 0.0, [], [], None
    for r in rows:
        if prev is not None:
            if r["group"] == "ipt" and r.get("theta") == rd.THETAS[1]:
                y += 0.36                                   # theta 1.06 just under theta 1.04
            else:
                y += 0.64 if prev["group"] == "ipt" and r["group"] == "ipt" else 1.0
                if r["group"] != prev["group"] and not (prev["group"] == "pair" and r["group"] == "6k"):
                    y += 0.55                               # gap between blocks; 11.6 K / 6 K pairs stay tight
        ys.append(y)
        if r["label"]:
            labels.append((y + (0.18 if r["group"] == "ipt" else 0.0), r["label"]))
        prev = r

    qmc_resets = [x["reset"] for x in rows[0]["wins"]]
    for k in (1, 2):
        ax.axvline(k, color=GRID, lw=0.8, zorder=0)
    for rs in qmc_resets:                               # QMC #2 resets as the reference
        ax.axvline(rs, color=INK, lw=0.6, ls=(0, (2, 2)), alpha=0.55, zorder=1)

    for r, yy in zip(rows, ys):
        lw = 3.2 if r["group"] == "ipt" else 5.0
        alpha = 0.55 if r.get("theta") == rd.THETAS[0] else 1.0
        for b in r.get("brackets", []):                 # 6 K reset brackets: true reset lies inside
            ax.add_patch(Rectangle((b[0], yy - 0.32), b[1] - b[0], 0.64, facecolor="none",
                                   edgecolor=C_6K, hatch="////", lw=0.0, alpha=0.45, zorder=1))
        for x in r["wins"]:
            ax.plot([x["start"], x["reset"]], [yy, yy], color=r["color"], lw=lw, alpha=alpha,
                    solid_capstyle="butt", zorder=3)
            ax.plot([x["reset"]] * 2, [yy - 0.3, yy + 0.3], color=r["color"], lw=1.2, alpha=alpha, zorder=3)
        for m in r.get("missing", []):
            ax.plot(m, yy, marker="x", ms=4.5, mew=1.1, color=INK2, zorder=4, ls="none")

    ax.set_yticks([l[0] for l in labels], [l[1] for l in labels])
    ax.tick_params(axis="y", length=0, labelsize=7.8)
    for tl, (_, lab) in zip(ax.get_yticklabels(), labels):
        tl.set_color(INK)
    ax.invert_yaxis()
    ax.set_xlim(0, NU_MAX)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
    ax.set_xlabel("filling ν")
    ax.spines["left"].set_visible(False)

    # per-interval bias annotations (IPT twins minus QMC #2, and strain minus no strain)
    sc = bias["strain_control"]
    top = ax.get_ylim()[1]
    for k in rd.INTERVALS:
        ax.text(k + 0.5, top - 0.35,
                f"k = {k}\nIPT−QMC  Δw {bias['delta_width'][k]:+.2f}, Δreset {bias['delta_reset'][k]:+.2f}\n"
                f"strain     Δw {sc['delta_width_strain'][k]:+.2f}, Δreset {sc['delta_reset_strain'][k]:+.2f}",
                ha="center", va="bottom", fontsize=6.8, color=INK2, linespacing=1.25)

    handles = [Line2D([], [], color=C_QMC, lw=4, label="CT-QMC #2 (reference)"),
               Line2D([], [], color=C_IPT, lw=3, alpha=0.55, label="IPT θ 1.04° (upper)"),
               Line2D([], [], color=C_IPT, lw=3, label="IPT θ 1.06° (lower)"),
               Line2D([], [], color=C_STRAIN, lw=4, label="CT-QMC #3, 0.15 % strain"),
               Line2D([], [], color=INK, lw=0.6, ls=(0, (2, 2)), label="QMC #2 resets")]
    if have_runs:
        handles += [Line2D([], [], color=C_6K, lw=4, label="IPT 6 K run"),
                    Line2D([], [], color=INK2, marker="x", ls="none", ms=4.5, label="non-converged ν"),
                    Patch(facecolor="none", edgecolor=C_6K, hatch="////", alpha=0.6, label="6 K reset bracket")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.075), ncol=4, fontsize=7,
              handlelength=2.2, columnspacing=1.4)
    ax.set_title("(a) Pinned windows (|ω| < 4 meV): IPT vs CT-QMC, strain and temperature",
                 loc="left", fontweight="bold", pad=42)
    if not have_runs:
        ax.text(0.0, -0.16, "6 K rows omitted: runs/ not found (gitignored solver output).",
                transform=ax.transAxes, fontsize=7, color=INK2)


def panel_b(ax, q):
    s = q["scores"]
    offs = {0.7: -0.22, 0.8: 0.0, 0.9: 0.22}
    true_eps = q["true_point"]["eps"]
    ax.axvspan(true_eps - 0.45, true_eps + 0.45, color="#f2f2f2", zorder=0, lw=0)
    ax.text(true_eps, 0.02, "true ε\n(QMC #2)", transform=ax.get_xaxis_transform(), ha="center",
            va="bottom", fontsize=6.8, color=INK2)
    rng = np.random.default_rng(0)
    xpos = {}
    for wv, col in W0W1_RAMP.items():
        names = [n for n, v in s.items() if abs(v["w0w1"] - wv) < 1e-6]
        for n in names:                                  # remember each dot's jittered x for mark()
            xpos[n] = s[n]["eps"] + offs[wv] + rng.uniform(-0.05, 0.05)
        pts = [(xpos[n], s[n]["score"]) for n in names]
        x, yv = zip(*pts)
        ax.scatter(x, yv, s=22, color=col, edgecolor="white", linewidth=0.8, zorder=3,
                   label=f"w0/w1 = {wv:g}  (n = {len(pts)})")

    def mark(name, text, xy_text, ha):
        """Ring a candidate and label it from a fixed spot in empty data space (no collisions)."""
        v = s[name]
        x0, y0 = xpos[name], v["score"]
        ax.scatter([x0], [y0], s=70, facecolor="none", edgecolor=INK, linewidth=1.0, zorder=4)
        ax.annotate(text, (x0, y0), xytext=xy_text, fontsize=7, ha=ha, va="center", color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=4), zorder=5)

    b = q["best"]
    n = q["n_candidates"]
    bw = q["best_by_w0w1"]
    nm9 = bw[0.9]["cascade"]
    d89 = bw[0.8]["score"] - bw[0.9]["score"]
    mark(b["cascade"], f"best: θ {b['theta']:.2f}°, ε {b['eps']:g}, w0/w1 {b['w0w1']:g}  ·  "
                       f"r = {b['score']:.3f} (rank 1/{n})", (8.6, 0.703), "right")
    mark(nm9, f"best w0/w1 = 0.9: r = {bw[0.9]['score']:.3f}  (Δr vs 0.8 = {d89:.3f})", (8.6, 0.678), "right")
    for nm, yt in zip(rd.IPT_TWINS, (0.455, 0.425)):
        v = q["twin_ranks"][nm]
        mark(nm, f"true-ε twin θ {s[nm]['theta']:.2f}°: rank {v['rank']}/{n}, r = {v['score']:.3f}",
             (7.15, yt), "left")

    ax.set_xticks(list(rd.EPS_GRID))
    ax.set_xlim(min(rd.EPS_GRID) - 0.6, max(rd.EPS_GRID) + 0.6)
    ax.set_xlabel("ε of the IPT candidate (jittered by w0/w1)")
    ax.set_ylabel("Baseline correlation r with QMC #2")
    ax.set_ylim(top=0.715)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=7, handletextpad=0.3, borderaxespad=0.2)
    ax.set_title(f"(b) A grid matcher reads QMC #2 as ε = {b['eps']:g}  ({n} IPT cascades, Baseline)",
                 loc="left", fontweight="bold")


def plot1():
    bias = rd.qmc_bias()
    q = rd.qmc_baseline_check()
    fig, (a, b) = plt.subplots(1, 2, figsize=(14.5, 6.4), gridspec_kw=dict(width_ratios=[1.45, 1.0], wspace=0.22))
    panel_a(a, bias)
    panel_b(b, q)
    fig.text(0.01, -0.035,
             "θ ≈ 1.05°, w0/w1 = 0.8, 11.6 K, symmetric phase unless stated. Window edges halfway between pinned and "
             "unpinned points (IPT step 0.1, QMC step 0.025).\nΔ values: IPT twins θ 1.04/1.06° ε 6 minus QMC #2; "
             "QMC #3 minus QMC #2. (b): QMC A_tot rendered as the f channel through cascade_hunters.baseline.",
             fontsize=6.5, color=INK2)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "qmc_solver_strain_temp.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- Plots 2 and 3
LIVE = ROOT / "docs" / "d_task3_live.json"
MAIN4 = ("wong2020/fig1c_low_res", "oh2021/fig1c", "choi2021natphys/fig4a", "zhang2026/fig1b")
# categorical slots 1-4 of the validated palette (validate_palette.js: all checks pass, light mode);
# contrast < 3:1 for orange/aqua is relieved by direct labels and a distinct marker per dataset.
DS_COLOR = {"wong2020": "#257de0", "oh2021": "#f47230", "choi2021natphys": "#00b894", "zhang2026": "#6a4ce2"}
DS_MARK = {"wong2020": "o", "oh2021": "s", "choi2021natphys": "D", "zhang2026": "^"}
DS_SHORT = {"wong2020": "Wong", "oh2021": "Oh", "choi2021natphys": "Choi", "zhang2026": "Zhang"}
C_WIN, C_RESET = "#f47230", "#00b894"


def r2(x):
    """Round half away from zero to 2 decimals (matches the writeup: -0.695 -> -0.70, -0.585 -> -0.59)."""
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _win_diff(res, parts):
    """Window-width difference text for one axis choice: 'unusable (2.8 ν)' if the median detected window
    is wider than 2 ν (whole half-maps read as one window, B-19's failure mode), '–' if none matched,
    else the signed data - IPT median over matched pairs."""
    med = res["win_width_data_median"]
    if med == med and med > 2.0:
        return f"unusable ({med:.1f} ν)"
    d = res["win_width_diff"]
    return "–" if d != d else f"{r2(d):+.2f}"


def _live():
    import json
    if not LIVE.exists():
        return None
    return json.loads(LIVE.read_text())


def _maps(key, fit):
    """(real prepared map on fitted axes, rendered best-fit IPT map) via B's extraction (b_fit_residuals)."""
    import importlib.util
    import cascade_hunters as ch
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("b_fit_residuals", ROOT / "scripts" / "b_fit_residuals.py")
    bfr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bfr)
    ds, p = key.split("/")
    v0, dv = rd.calibration(ch.load_experiment(ds, p)["panel_meta"])
    row = dict(dataset=ds, panel=p, v_cnp_nom=v0, dv_per_nu_nom=dv, **fit["axes"])
    return bfr.data_map(row, "fitted"), bfr.theory_map(fit["cascade"])


def _overlay(ax, parts):
    for w in parts["pinned_windows"]:
        ax.plot([w["center_nu"] - w["width"] / 2, w["center_nu"] + w["width"] / 2], [0, 0], color=C_WIN,
                lw=3.0, solid_capstyle="butt", zorder=4)
    for r in parts["resets"]:
        ax.axvline(r["nu"], color=C_RESET, lw=1.0, ls=(0, (3, 2)), zorder=4)


def _map_ax(ax, M, title, parts, ylabel):
    d, b, nu = M
    vmax = np.nanpercentile(d, 99.5) or 1.0
    ax.pcolormesh(nu, b, d, cmap="Greys", vmin=0, vmax=vmax, shading="nearest", rasterized=True)
    _overlay(ax, parts)
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(-40, 40)
    ax.set_title(title, loc="left", fontsize=8.2)
    if ylabel:
        ax.set_ylabel("E (meV)")
    ax.tick_params(labelsize=7)


def plot2(live):
    fits, feats, abl = live["fits"], live["j1_features"], live["j1_ablation"]
    fig = plt.figure(figsize=(15.5, 9.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.95], hspace=0.55, wspace=0.18)
    for j, key in enumerate(MAIN4):
        f = fits[key]["fits"]["pinned"]
        real, ipt = _maps(key, f)
        fe = feats[key]
        rf = fe["fitted"]["residuals"]
        a0, a1 = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
        _map_ax(a0, real, f"{key}\nreal STM, fitted pinned axes  (r* = {f['r_star']:.3f})", fe["fitted"]["data"], j == 0)
        ra = fe["authors"]["residuals"]
        tf, ta = _win_diff(rf, fe["fitted"]["data"]), _win_diff(ra, fe["authors"]["data"])
        wtxt = ("no window matched" if tf == ta == "–" else
                f"window Δ: fitted {tf} · authors {ta}")
        _map_ax(a1, ipt, f"best fit {f['cascade']} (rendered IPT)\n{wtxt}", fe["theory"], j == 0)
        a1.title.set_fontsize(7.6)
        a1.set_xlabel("filling ν")
    # ablation strip: delta theta (refit, pinned axes) per mask; hollow = top-1 cascade unchanged
    ax = fig.add_subplot(gs[2, :])
    masks = ("only_E_le_10", "only_E_gt_10", "hide_phonon_22")
    mlab = {"only_E_le_10": "|E| ≤ 10", "only_E_gt_10": "|E| > 10", "hide_phonon_22": "|E| > 22"}
    xs = []
    for i, key in enumerate(MAIN4):
        ds = key.split("/")[0]
        for k, m in enumerate(masks):
            x = abl[key].get(f"refit:{m}")
            if not x:
                continue
            xpos = i * 4 + k
            xs.append((xpos, mlab[m]))
            if x["status"] != "ok":
                ax.text(xpos, 0, "unfit", ha="center", fontsize=7, color=INK2)
                continue
            filled = x["top1_changed"]
            ax.scatter([xpos], [x["d_theta"]], s=60, marker=DS_MARK[ds], zorder=3,
                       facecolor=DS_COLOR[ds] if filled else "white", edgecolor=DS_COLOR[ds], linewidth=1.4)
            below = x["d_theta"] < 0          # negative shifts: label under the dot, clear of the y = 0 line
            ax.annotate(f"Δmax_p {r2(x['d_max_p']):+.2f}\nΔε {x['d_eps']:+g}", (xpos, x["d_theta"]),
                        xytext=(0, -20 if below else 10), textcoords="offset points", ha="center",
                        va="top" if below else "bottom", fontsize=6.4, color=INK2)
        ax.text(i * 4 + 1, 1.02, key, transform=ax.get_xaxis_transform(), ha="center", fontsize=7.6, color=INK)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axhspan(-0.02, 0.02, color="#f2f2f2", zorder=0, lw=0)
    ax.set_xticks([x for x, _ in xs], [l for _, l in xs], fontsize=7)
    ax.set_xlabel("kept energy window (meV): |E| ≤ 10 = pinning region only, |E| > 10 = branches only, "
                  "|E| > 22 = Zhang's phonon gap hidden", fontsize=7.4)
    ax.set_ylabel("Δθ vs full-map fit (deg)")
    ax.set_xlim(-0.8, 15)
    lo = min([-0.06] + [abl[k][f"refit:{m}"]["d_theta"] for k in MAIN4 for m in masks
                        if abl[k].get(f"refit:{m}", {}).get("status") == "ok"])
    hi = max([0.06] + [abl[k][f"refit:{m}"]["d_theta"] for k in MAIN4 for m in masks
                       if abl[k].get(f"refit:{m}", {}).get("status") == "ok"])
    ax.set_ylim(lo - 0.07, hi + 0.08)          # room for labels under negative shifts and above the top dot
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("J1 energy-window ablation (pinned axes refit, C's true-exclusion mask): Δθ per mask; "
                 "filled = top-1 cascade changed, hollow = unchanged; grey band = ±0.02° tolerance",
                 loc="left", fontweight="bold", fontsize=8.6, pad=16)
    handles = [Line2D([], [], color=C_WIN, lw=3, label="pinned window (B's find_pinned_windows)"),
               Line2D([], [], color=C_RESET, lw=1, ls=(0, (3, 2)), label="reset (B's find_resets)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, fontsize=7.6)
    fig.text(0.01, 0.005, "Window Δ = median data − IPT width over matched windows (ν), on C's fitted axes and on "
             "the authors' calibration; 'unusable' = median detected window > 2 ν.\nBoth maps go through B's prepare_real (|E| ≤ 40 meV, row-median and 6 mV background removed). "
             "Real ν from C's pinned AxisFit; each column de-shifted by de0 + γ_tip·ν (B-16). Numbers from "
             "docs/d_task3_live.json.", fontsize=6.5, color=INK2)
    path = OUT / "ppc_real_vs_ipt.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot3(live):
    fits, cons, off = live["fits"], live["consistency"]["pairs"], live.get("offgrid", {})
    have_off = "panels" in off          # read from docs/d_task3_live.json, so fresh clones get the overlay
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.5, 6.4), gridspec_kw=dict(width_ratios=[1.6, 1.0], wspace=0.28))
    ax.axvspan(0.995, 1.105, color="#f4f4f4", zorder=0, lw=0)
    ax.text(1.05, 10.75, "shipped IPT grid (θ 1.00–1.10°)", ha="center", fontsize=7, color=INK2)
    if have_off:
        ax.axvspan(1.115, 1.165, color="#fbe9df", zorder=0, lw=0)
        ax.text(1.14, 10.75, "off-grid sweeps\n(1.12–1.16°, ε 6/8)", ha="center", fontsize=7, color=INK2)
        for n in off["extra"]:
            t, e = float(n[2:6]), float(n.split("eps")[1])
            ax.scatter([t], [e], marker="+", s=30, color=INK2, lw=0.8, zorder=2)
    label_off = {"wong2020/fig1c_low_res": (8, -15), "wong2020/fig1c_high_res": (10, 7),
                 "oh2021/fig1c": (-10, 0), "choi2021natphys/fig4a": (8, 8), "zhang2026/fig1b": (4, -15)}
    for key, r in fits.items():
        ds = key.split("/")[0]
        f, p = r["fits"]["free"], r["fits"]["pinned"]
        col = DS_COLOR[ds]
        jitter = 0.004 if key.endswith("high_res") else 0.0
        ax.annotate("", (p["theta"] + jitter, p["eps"]), (f["theta"] + jitter, f["eps"]),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, shrinkA=5, shrinkB=6), zorder=3)
        ax.scatter([f["theta"] + jitter], [f["eps"]], marker=DS_MARK[ds], s=46, facecolor="white", edgecolor=col,
                   lw=1.3, zorder=4)
        ax.scatter([p["theta"] + jitter], [p["eps"]], marker=DS_MARK[ds], s=58, color=col, edgecolor="white",
                   lw=0.8, zorder=5)
        dx, dy = label_off.get(key, (8, 8))
        ax.annotate(f"{DS_SHORT[ds]} {key.split('/')[1]}  (w0/w1 {p['w0w1']:g})", (p["theta"] + jitter, p["eps"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK,
                    ha="left" if dx > 0 else "right", va="center" if dy == 0 else "baseline")
    if have_off:
        o86, o92 = off["panels"]["oh2021/fig1c"]["86"]["fits"]["pinned"], off["panels"]["oh2021/fig1c"]["92"]["fits"]["pinned"]
        ax.annotate("", (o92["theta"], o92["eps"]), (o86["theta"], o86["eps"]),
                    arrowprops=dict(arrowstyle="-|>", color=DS_COLOR["oh2021"], lw=1.3, ls=(0, (4, 2)),
                                    shrinkA=6, shrinkB=6, connectionstyle="arc3,rad=-0.25"), zorder=3)
        ax.scatter([o92["theta"]], [o92["eps"]], marker="s", s=70, facecolor=DS_COLOR["oh2021"], edgecolor=INK,
                   lw=1.0, zorder=6)
        ax.annotate(f"Oh fig1c, 92 cascades (pinned)\n{o92['cascade']}  r* {o92['r_star']:.3f}",
                    (o92["theta"], o92["eps"]), xytext=(4, -22), textcoords="offset points", fontsize=7,
                    color=INK, ha="right")
    else:
        ax.text(1.14, 6.0, "off-grid overlay omitted:\nruns/offgrid_hf not found\n(gitignored solver output)",
                fontsize=7, color=INK2, ha="center", va="center")
    # post-hoc author angles, kept in a separate strip under the axis (never fed to the verdicts)
    import cascade_hunters as ch
    by_angle = {}
    for key in fits:
        ds, p = key.split("/")
        th = ch.load_experiment(ds, p)["panel_meta"].get("twist_angle_deg")
        if isinstance(th, (int, float)) and ds not in by_angle.setdefault(th, []):
            by_angle[th].append(ds)
    for th, dss in by_angle.items():
        for i, ds in enumerate(dss):          # one tick per dataset, stacked so none hides another
            ax.plot([th], [2.95 - 0.32 * i], marker="|", ms=8, mew=2, color=DS_COLOR[ds], zorder=5)
        ax.text(th + 0.002, 2.95, " / ".join(DS_SHORT[d] for d in dss) + f"  {th:g}°", ha="left", va="center",
                fontsize=6.6, color=INK2)
    ax.axhline(3.3, color=GRID, lw=0.8)
    ax.text(0.986, 3.12, "authors' angles\n(post-hoc only)", fontsize=6.5, color=INK2, va="center")
    ax.set_xlim(0.98, 1.18)
    ax.set_ylim(1.6, 11.2)
    ax.set_yticks(range(4, 11))
    ax.set_xlabel("θ (deg)")
    ax.set_ylabel("ε")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    verdict = ("Blind verdicts (every panel, blind_verdicts()):\n  θ: provisional (uncalibrated-sigma"
               "; boundary-capped / axis-sensitive where marked in §3.2)\n  ε: refused: biased (QMC bias censored)\n"
               "  w0/w1: refused: uncalibrated")
    ax.text(0.995, 7.2, verdict, fontsize=6.8, color=INK, va="top",
            bbox=dict(facecolor="white", edgecolor=GRID, boxstyle="round,pad=0.4"))
    handles = [Line2D([], [], marker="o", ls="none", mfc="white", mec=INK2, label="free axes"),
               Line2D([], [], marker="o", ls="none", color=INK2, label="pinned axes (primary)")]
    handles += [Line2D([], [], marker=DS_MARK[d], ls="none", color=c, label=DS_SHORT[d]) for d, c in DS_COLOR.items()]
    if have_off:
        handles.append(Line2D([], [], color=DS_COLOR["oh2021"], ls=(0, (4, 2)), label="Oh: 86 → 92 cascades"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=7, ncol=4,
              facecolor="white", framealpha=1.0, frameon=True, edgecolor=GRID)
    ax.set_title("(a) Where each panel lands in (θ, ε): free → pinned", loc="left", fontweight="bold")

    # (b) consistency: |dtheta| per pair with the pre-registered rule
    keys = list(cons)
    intra = [k for k in keys if cons[k]["kind"].startswith("intra")][0]
    rule = abs(cons[intra]["per_parameter"]["theta"]["delta"]) + 0.02
    bars = [(k, abs(cons[k]["per_parameter"]["theta"]["delta"]), cons[k]["kind"].split(" (")[0], False) for k in keys]
    if have_off:      # the same cross-device pair on the 92-cascade library: Oh moves to the 1.16 deg edge
        th_w = fits["wong2020/fig1c_low_res"]["fits"]["pinned"]["theta"]
        th_o = off["panels"]["oh2021/fig1c"]["92"]["fits"]["pinned"]["theta"]
        bars.insert(1, ("wong2020/fig1c_low_res vs oh2021/fig1c (92 cascades)", abs(th_o - th_w),
                        "cross-device, 92 cascades", True))
    keys = [b[0] for b in bars]
    ys = np.arange(len(bars))
    for y, (k, d, kind, hatched) in zip(ys, bars):
        col = DS_COLOR["wong2020"] if k == intra else DS_COLOR["oh2021"]
        if hatched:
            bx.barh(y, d, height=0.5, facecolor="white", edgecolor=col, hatch="////", lw=1.2, zorder=3)
        else:
            bx.barh(y, d, height=0.5, color=col, zorder=3)
        bx.text(d + 0.002, y, f"{d:.2f}°  ({kind})", va="center", fontsize=7.2)
    bx.axvline(0.02, color=INK2, lw=0.8, ls=(0, (2, 2)))
    bx.text(0.02, len(keys) - 0.45, "±0.02° tol.", fontsize=6.6, color=INK2, ha="center")
    bx.axvline(rule, color=INK, lw=0.9)
    bx.text(rule, -0.62, f"rule: intra + 0.02 = {rule:.2f}°", fontsize=6.6, color=INK, ha="center")
    bx.set_yticks(ys, [k.replace("wong2020/", "Wong ").replace("oh2021/", "Oh ").replace(" vs ", "\nvs ") for k in keys],
                  fontsize=7)
    bx.invert_yaxis()
    bx.set_xlabel("|Δθ| between pinned fits (deg)")
    bx.set_xlim(0, max(0.1, max(b[1] for b in bars) * 1.6, rule * 1.3))
    bx.set_ylim(len(keys) - 0.3, -0.9)
    bx.grid(axis="x", color=GRID, lw=0.5)
    bx.set_axisbelow(True)
    bx.set_title("(b) Intra-device (Wong low vs high res) vs cross-device", loc="left", fontweight="bold")
    path = OUT / "verdicts_consistency_offgrid.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print("wrote", plot1().relative_to(ROOT))
    live = _live()
    if live is None:
        print(f"Plots 2-3 skipped: {LIVE.relative_to(ROOT)} missing (run scripts/task3_live.py)")
    else:
        for fn in (plot2, plot3):
            print("wrote", fn(live).relative_to(ROOT))
    sys.exit(0)
