"""Human-readable report (Markdown) and optional figures."""

from __future__ import annotations

from pathlib import Path


def _f(x, fmt="{:.3f}"):
    """Format a number; None, NaN or anything unformattable becomes a dash."""
    try:
        if x is None or x != x:
            return "–"
        return fmt.format(x)
    except (TypeError, ValueError):
        return "–"


def _setting_lines(st: dict, amb: dict) -> list[str]:
    if not st or st.get("z") is None:
        return []
    rule = {"c": "h0l with odd l", "a": "h0l with odd h", "n": "h0l with odd h + l"}.get(st.get("glide"), "h0l")
    line = (f"- global a/c setting from the {st.get('glide')}-glide absences: in {st.get('n_absent_weaker')} "
            f"of {st.get('n_pairs')} reflection pairs related by P, the member that must be absent "
            f"({rule}) is the weaker one (mean I {_f(st.get('mean_i_absent'), '{:.1f}')} vs "
            f"{_f(st.get('mean_i_partner'), '{:.1f}')}; signed-rank z = {_f(st.get('z'), '{:.1f}')})")
    if st.get("flipped_all"):
        line += (f". Every frame was relabelled (z before {_f(st.get('z_before'), '{:.1f}')}), "
                 f"overruling the geometric choice above, which rests on the 0.3 % a/c length "
                 f"difference that the measured pattern ellipticity can mask")
    return [line]


def markdown(summ: dict, rows: list[dict]) -> str:
    fr, ix, amb, mg = summ["frames"], summ["indexing"], summ["ambiguity"], summ.get("merging", {})
    cell = summ["cell"]
    L = ["# ReIndexED run report", ""]
    L += [f"Cell a = {cell['a']}, b = {cell['b']}, c = {cell['c']} Å, β = {cell['beta']}° "
          f"(only the metric is used). Merge symmetry: {summ['merge_symmetry']}. "
          f"Lorentz-precession correction: {'on' if summ['lorentz_correction'] else 'off'}.", ""]
    L += ["## Pseudo-symmetry found from the metric", ""]
    for o in summ["pseudo_symmetry"]:
        L.append(f"- {o['operator']}: metric distortion {o['metric_distortion']:.4f}, "
                 f"spots move at most {o['max_shift_px']:.2f} px")
    L += ["", "## Frames", "",
          "| total | kept by Quality Gate | indexed | A/B decided | left out of merge |",
          "|---|---|---|---|---|",
          f"| {fr['total']} | {fr['kept_by_quality_gate']} | {fr['indexed']} | "
          f"{fr['with_ab_decision']} | {fr['excluded_from_merge']} |", ""]
    L += ["## Indexing", "",
          f"- median position rms: {_f(ix['median_rms_px'], '{:.2f}')} px",
          f"- median fraction of spots indexed: {_f(ix['median_indexed_fraction'], '{:.2f}')}",
          f"- median chance-corrected score: {_f(ix['median_chance_corrected'], '{:.2f}')}",
          f"- global detector scale: {_f(summ['calibration'].get('scale'), '{:.4f}')} "
          f"(MAD {_f(summ['calibration'].get('scale_mad'), '{:.4f}')}, "
          f"{summ['calibration'].get('n_frames', 0)} frames)", ""]
    L += ["## Ambiguity resolution", "",
          f"- frames compared: {amb.get('n_frames', 0)}, flipped to P h: {amb.get('n_flipped', 0)}",
          f"- median margin z(chosen) − z(other): {_f(amb.get('median_margin'), '{:.2f}')}",
          f"- median bootstrap stability: {_f(amb.get('median_stability'), '{:.2f}')}",
          f"- global labelling from geometry: Δχ² = {_f(amb.get('geometry_delta_chi2'), '{:.1f}')} "
          f"({'flipped' if amb.get('global_flip') else 'kept'})"
          + (f"; overruled by the {amb['relabelled_by']} (see Merged data)" if amb.get("relabelled_by") else ""),
          ""]
    if amb.get("note"):
        L += [f"> {amb['note']}", ""]
    if mg and "cc_half" in mg:
        cc, comp = mg.get("cc_half") or {}, mg.get("completeness") or {}
        gmax = comp.get("g_max")
        pct = None if comp.get("completeness") is None else comp["completeness"] * 100
        L += ["## Merged data", "",
              f"- {mg.get('n_observations')} observations from {mg.get('frames_merged')} frames → "
              f"{mg.get('n_unique')} unique reflections, mean multiplicity "
              f"{_f(mg.get('mean_multiplicity'), '{:.2f}')}",
              f"- CC½ {_f(cc.get('cc_half'))} ± {_f(cc.get('cc_half_sd'))}, "
              f"completeness {_f(pct, '{:.1f}')} % to {_f(1 / gmax if gmax else None, '{:.2f}')} Å, "
              f"I/σ per merged reflection: median {_f(mg.get('median_i_over_sigma'), '{:.1f}')}, "
              f"mean {_f(mg.get('mean_i_over_sigma'), '{:.1f}')}",
              *_setting_lines(mg.get("setting") or {}, amb),
              f"- theta check of the reflection list: relative deficit "
              f"{_f((mg.get('theta_check') or {}).get('relative_deficit'), '{:.1e}')}",
              "", "| d (Å) | CC½ |", "|---|---|"]
        for sh in cc.get("shells", []):
            dmax = "∞" if sh.get("d_max") is None else f"{sh['d_max']:.2f}"
            L.append(f"| {dmax} – {_f(sh.get('d_min'), '{:.2f}')} | {_f(sh.get('cc_half'))} |")
        L.append("")
    elif mg.get("note"):
        L += ["## Merged data", "", f"> {mg['note']}", ""]
    if summ.get("remerged_from_csv"):
        L += ["> Scaling and merging were repeated from `frames.csv` and `unmerged.csv` "
              "(`reindexed remerge`), keeping the run's A/B decisions and exclusions. The acquisition "
              "feedback below is kept from the original run"
              + ("; its crystal directions [uvw] were computed in each frame's geometric labelling, "
                 "before the A/B decisions, so the named preferred axis is approximate (the Bingham "
                 "test is unaffected: mixing labellings can only weaken a preferred orientation)."
                 if (mg.get("setting") or {}).get("flipped_all") or amb.get("n_flipped") else "."), ""]
    L += feedback_markdown(summ.get("acquisition_feedback") or {})
    flagged = [r for r in rows if r.get("flags") or r.get("excluded")]
    L += ["## Flagged frames", ""]
    if not flagged:
        L.append("None.")
    else:
        L += ["| frame | flags | excluded |", "|---|---|---|"]
        for r in flagged[:200]:
            L.append(f"| {r['frame']} | {r.get('flags', '')} | {r.get('excluded', '')} |")
    L += ["", "Flags: `zone-axis-dynamical` beam within 2° of a low-index zone (down-weighted); "
          "`unstable-AB` bootstrap agreement below 0.8; `low-margin-AB` margin below 2 (about 95 %); `small-overlap` fewer than 20 reflections shared with the reference; "
          "`rank-disagrees` Spearman prefers the other indexing; `weak-indexing` chance-corrected score below 0.3.",
          ""]
    return "\n".join(L)


def plots(s, rows, report_dir) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    report_dir = Path(report_dir)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    def finite(vals):
        return [float(v) for v in vals if v is not None and np.isfinite(v)]

    m = finite(r.get("ab_margin") for r in rows)
    if m:
        ax[0].hist(m, bins=30, color="0.2")
        ax[0].axvline(1, color="tab:red", lw=1)
    ax[0].set(title="A/B decision margin per frame", xlabel="z(chosen) − z(other)", ylabel="frames")
    if s.stats.get("cc_half"):
        sh = s.stats["cc_half"]["shells"]
        x = [0.5 * (a["g_min"] + a["g_max"]) for a in sh]
        ax[1].plot(x, [np.nan if a["cc_half"] is None else a["cc_half"] for a in sh], "o-", color="0.2")
    ax[1].set(title="CC½ by resolution", xlabel="|g| (1/Å)", ylim=(-0.1, 1.05))
    rms = finite(r.get("rms_px") for r in rows if r.get("indexed_ok"))
    if rms:
        ax[2].hist(rms, bins=30, color="0.2")
    ax[2].set(title="Indexing rms per frame", xlabel="px")
    fig.tight_layout()
    fig.savefig(report_dir / "summary.png", dpi=130)
    plt.close(fig)


def feedback_markdown(fb: dict) -> list[str]:
    """Section for the microscope operator: what the data say about the instrument."""
    if not fb or fb.get("error"):
        return ["## Acquisition feedback", "", f"> skipped: {fb.get('error', 'no data')}", ""] if fb else []
    L = ["## Acquisition feedback for the microscope", "",
         "Measured from this run's frames with the cell metric only. See `feedback.png`.", ""]
    rec = fb.get("recommendations") or []
    L += [f"{i}. {r}" for i, r in enumerate(rec, 1)] or ["No action needed from the numbers below."]
    L.append("")
    fr, sig, cal = fb.get("frames") or {}, fb.get("signal") or {}, fb.get("calibration") or {}
    bc, el, ori = fb.get("beam_centre") or {}, fb.get("ellipticity") or {}, fb.get("orientations") or {}
    L += ["| Quantity | Value |", "|---|---|"]
    if fr:
        L.append(f"| Hit rate (indexable frames) | {_f(fr.get('hit_rate'), '{:.0%}')} of {fr.get('total')} |")
    if sig:
        L.append(f"| Usable reflections per frame (I/σ > 3) | {_f(sig.get('median_usable_per_frame'), '{:.0f}')} "
                 f"vs {_f(sig.get('median_spots_found_per_frame'), '{:.0f}')} found by spot finding |")
        L.append(f"| Dose-equivalent gain, weak reflections | {_f(sig.get('dose_equivalent_gain_weak'), '{:.2f}')}× "
                 f"(profile fitting vs summation integration) |")
    if cal:
        L.append(f"| Camera constant | {_f(cal.get('suggested_calibration'), '{:.6f}')} Å⁻¹/px "
                 f"({_f(cal.get('camera_length_error_percent'), '{:+.2f}')} ± "
                 f"{_f(cal.get('standard_error_percent'), '{:.2f}')} % vs nominal) |")
    if bc:
        L.append(f"| Direct-beam position | median ({bc['median_px'][0]:.1f}, {bc['median_px'][1]:.1f}) px, "
                 f"typical offset {_f(bc.get('spread_px'), '{:.1f}')} px, max {_f(bc.get('max_offset_px'), '{:.0f}')} px |")
    if el:
        sigf = "significant" if el["ellipticity_percent"] > 2 * el["ellipticity_sd_percent"] else "not significant"
        L.append(f"| Ellipticity of the pattern | {el['ellipticity_percent']:.2f} ± {el['ellipticity_sd_percent']:.2f} % "
                 f"at {el['major_axis_deg']:.0f}° ({sigf}, {el['n_frames']} frames) |")
    if ori:
        L.append(f"| Frames within 2° of a zone axis | {_f(ori.get('fraction_near_zone_axis'), '{:.0%}')} |")
        L.append(f"| Preferred orientation | {ori['fraction_within_cone']:.0%} of beams within {ori['cone_deg']:.0f}° "
                 f"of {ori['preferred_zone']} (random {ori['fraction_within_cone_if_random']:.0%}); "
                 f"uniformity p = {ori['uniformity_p_value']:.1e}, {ori['n_frames']} frames |")
    L.append("")
    pr = fb.get("precession") or {}
    if pr.get("angles_deg"):
        L += ["Same orientations at other precession semi-angles:", "",
              "| Semi-angle | Reflections per frame | Shared by two frames | d_min of fully precessed data |",
              "|---|---|---|---|"]
        for a, n, sh, d in zip(pr["angles_deg"], pr["median_reflections_per_frame"],
                               pr.get("mean_shared_between_two_frames") or [None] * 9, pr["d_min_angstrom"]):
            cur = " (current)" if a == pr["current_deg"] else ""
            L.append(f"| {a:g}°{cur} | {_f(n, '{:.0f}')} | {_f(sh, '{:.0f}')} | {_f(d, '{:.2f}')} Å |")
        L.append("")
    return L


INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"


def _style(ax, title, xlabel, ylabel=None):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plots_feedback(s, report_dir) -> None:
    """feedback.png: six panels on the instrument, from this run's frames."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    import numpy as np

    fb = s.feedback or {}
    if not fb or fb.get("error"):
        return
    res = [r for _, r in sorted(s.results.items())]
    tabs = [r.table for r in res if r.table is not None]
    ixs = [r.indexing for r in res if r.indexing is not None and r.indexing.ok]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))
    fig.patch.set_facecolor("white")

    # (a) usable reflections per frame
    ax = axs[0, 0]
    x = np.array([t.observed.sum() for t in tabs])
    y = np.array([(np.isfinite(t.I / t.sigma) & (t.I / t.sigma > 3)).sum() for t in tabs])
    if len(x):
        top = max(x.max(), y.max()) * 1.1 + 1
        ax.plot([0, top], [0, top], color=INK2, lw=1, ls=(0, (3, 3)))
        ax.text(top * 0.97, top * 0.86, "same as\nspot finding", color=INK2, fontsize=8, ha="right", va="top")
        ax.scatter(x, y, s=40, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
        ax.set(xlim=(0, top), ylim=(0, top))
        g = (fb.get("signal") or {}).get("usable_gain")
        if g:
            ax.text(top * 0.04, top * 0.9, f"median {g:.1f}× more", color=INK, fontsize=10)
    _style(ax, "Usable reflections per frame", "spots found by spot finding", "reflections with I/σ > 3 (ReIndexED)")

    # (b) dose-equivalent gain on weak reflections
    ax = axs[0, 1]
    r = []
    for t in tabs:
        if t.sigma_box is None:
            continue
        snr = t.I / t.sigma
        ok = np.isfinite(t.sigma_box) & np.isfinite(snr) & (np.abs(snr) < 10) & (t.sigma > 0)
        r += list((t.sigma_box[ok] / t.sigma[ok]) ** 2)
    if r:
        r = np.clip(np.array(r), 0, 6)
        ax.hist(r, bins=40, color=BLUE, edgecolor="white", linewidth=0.8)
        med = float(np.median(r))
        ax.axvline(1, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.axvline(med, color=INK, lw=1.5)
        ax.text(med + 0.08, ax.get_ylim()[1] * 0.9, f"median {med:.2f}×", color=INK, fontsize=10,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.text(1.05, ax.get_ylim()[1] * 0.75, "no gain", color=INK2, fontsize=8)
    _style(ax, "Dose-equivalent gain, weak reflections", "(σ summation / σ profile fit)²", "reflections")

    # (c) precession scan
    ax = axs[0, 2]
    pr = fb.get("precession") or {}
    if pr.get("angles_deg"):
        a = np.array(pr["angles_deg"])
        n = np.array(pr["median_reflections_per_frame"], float)
        sh = np.array([np.nan if v is None else v for v in pr.get("mean_shared_between_two_frames", [])], float)
        ax.axvline(pr["current_deg"], color=INK2, lw=1, ls=(0, (3, 3)))
        ax.text(pr["current_deg"] + 0.05, n.max() * 0.6, "current", color=INK2, fontsize=8)
        ax.plot(a, n, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1, label="per frame")
        if sh.size == a.size:
            ax.plot(a, sh, color=ORANGE, lw=2, marker="o", ms=6, mec="white", mew=1, label="shared by two frames")
            ax.text(a[-1], sh[-1], "  shared", color=INK, fontsize=8.5, va="center")
        ax.text(a[-1], n[-1], "  per frame", color=INK, fontsize=8.5, va="center")
        ax.set_xlim(a.min() - 0.2, a.max() + 0.7)
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    _style(ax, "Same orientations, other precession angles", "precession semi-angle (°)", "reflections")

    # (d) beam position
    ax = axs[1, 0]
    c = np.array([ix.center for ix in ixs])
    if len(c):
        order = np.arange(len(c))
        sc = ax.scatter(c[:, 0], c[:, 1], c=order, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "seq", ["#9dc8f7", "#0e3d7e"]), s=40, edgecolor="white", linewidth=1, zorder=3)
        m = np.median(c, 0)
        ax.scatter([m[0]], [m[1]], marker="+", s=160, color=INK, lw=1.5, zorder=4)
        ax.text(m[0], m[1], "  median", color=INK, fontsize=8.5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.invert_yaxis()
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("frame order", color=INK2, fontsize=8.5)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=INK2, labelsize=8, length=0)
        cb.ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    _style(ax, "Direct-beam position on the detector", "x (px)", "y (px)")

    # (e) beam directions in the crystal frame (equal-area projection, axial)
    ax = axs[1, 1]
    if ixs:
        b = np.array([ix.R.T @ np.array([0.0, 0.0, 1.0]) for ix in ixs])
        A = s.cell.direct                  # columns a, b, c (Cartesian)
        ez = A[:, 2] / np.linalg.norm(A[:, 2])           # project along c
        ex = A[:, 0] - (A[:, 0] @ ez) * ez
        ex /= np.linalg.norm(ex)
        ey = np.cross(ez, ex)

        def proj(v):
            v = np.atleast_2d(v)
            v = v * np.sign(v @ ez + 1e-12)[:, None]
            z = np.clip(v @ ez, -1, 1)
            rr = np.sqrt(2 / (1 + z))
            return (v @ ex) * rr / np.sqrt(2), (v @ ey) * rr / np.sqrt(2)

        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(t), np.sin(t), color=INK2, lw=1)
        px, py = proj(b)
        ax.scatter(px, py, s=40, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
        for name, col in (("a", 0), ("b", 1), ("c", 2)):
            v = A[:, col] / np.linalg.norm(A[:, col])
            qx, qy = proj(v)
            ax.scatter(qx, qy, marker="s", s=30, color=INK, zorder=4)
            ax.text(qx[0] + 0.04, qy[0] + 0.04, name, color=INK, fontsize=10, fontweight="bold")
        ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), xticks=[], yticks=[])
        ax.set_aspect("equal")
        ori = fb.get("orientations") or {}
        if ori:
            ax.text(-1.08, -1.08, f"Bingham uniformity p = {ori['uniformity_p_value']:.1e} ({ori['n_frames']} frames)",
                    color=INK2, fontsize=8)
    _style(ax, "Beam direction in the crystal (equal-area)", "")
    ax.grid(False)

    # (f) completeness vs frames
    ax = axs[1, 2]
    cc = fb.get("completeness_curve") or {}
    if cc.get("n_frames"):
        n = np.array(cc["n_frames"])
        ax.plot(n, cc["completeness"], color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=1, label="measured")
        if cc.get("fitted_max_completeness") is not None:
            nn = np.linspace(1, max(n.max() * 2, cc.get("frames_for_90pct") or 0), 200)
            ax.plot(nn, cc["fitted_max_completeness"] * (1 - np.exp(-nn / cc["fitted_n0"])), color=ORANGE,
                    lw=2, ls=(0, (4, 3)), label="fit, extrapolated")
            ax.axhline(cc["fitted_max_completeness"], color=INK2, lw=1, ls=(0, (3, 3)))
            ax.text(nn[-1], cc["fitted_max_completeness"], f"limit {cc['fitted_max_completeness']:.0%}  ",
                    color=INK2, fontsize=8, ha="right", va="bottom")
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower right")
        ax.set_ylim(0, 1.02)
    else:
        ax.text(0.5, 0.5, "needs at least 4 merged frames", color=INK2, ha="center", va="center",
                transform=ax.transAxes, fontsize=10)
        ax.set(xticks=[], yticks=[])
    _style(ax, "Completeness vs frames merged", "frames merged", "completeness")
    fig.tight_layout(pad=1.5)
    fig.savefig(Path(report_dir) / "feedback.png", dpi=130, facecolor="white")
    plt.close(fig)
