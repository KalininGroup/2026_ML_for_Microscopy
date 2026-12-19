"""Cycle 13B: Generate pitch-ready animated GIFs (drift before/after + autonomous active agent)."""

from __future__ import annotations

import io
import sys
from pathlib import Path
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spectrotrack.active_sweep import _extract_subset_spectra
from spectrotrack.detect_track import discover_and_segment_defects
from spectrotrack.drift import build_aligned_cube, estimate_drift_multichannel_posegraph
from spectrotrack.io_ibw import load_ibw_dataset
from spectrotrack.preprocess import compress_current_asinh, masked_row_destripe, preprocess_all_frames
from spectrotrack.spectroscopy import extract_defect_spectrum


FLAG_COLORS = {
    "RELIABLE": "#16a34a",
    "WEAK_SIGNAL": "#d97706",
    "INDISTINGUISHABLE_BLIND": "#64748b",
    "SATURATED_CLIPPED": "#dc2626",
    "UNRELIABLE_ARTIFACT": "#9333ea",
}


def _fig_to_rgb(fig) -> np.ndarray:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    buf.seek(0)
    img = imageio.imread(buf)
    plt.close(fig)
    return img


def make_drift_before_after_gif(out_path: Path) -> None:
    """GIF 1: Side-by-side raw drifting/striped Dataset 1 vs. aligned/destriped with live defect flags."""
    frames_raw, sdir = load_ibw_dataset(ROOT / "data" / "raw" / "Dataset 1", sweep_direction="pos_to_neg")
    proc, rail_a, noise_a, asinh_a = preprocess_all_frames(frames_raw)
    shifts, _ = estimate_drift_multichannel_posegraph(proc, asinh_scale_a=asinh_a)
    cube = build_aligned_cube(proc, shifts, "Dataset 1", "MoS2", sdir, asinh_a, rail_a, noise_a)
    defects, _, _, _ = discover_and_segment_defects(cube)

    # Pick 1 frame per unique bias (41 frames, descending +2.0V -> -2.0V)
    seen = set()
    indices = []
    for i, b in enumerate(cube.biases_v):
        bk = round(float(b), 2)
        if bk not in seen:
            seen.add(bk)
            indices.append(i)

    gif_frames = []
    for idx in indices:
        bv = float(cube.biases_v[idx])
        raw_img = compress_current_asinh(frames_raw[idx].current_trace, asinh_a)
        aln_img = masked_row_destripe(compress_current_asinh(0.5 * (cube.current_trace[idx] + cube.current_retrace[idx]), asinh_a), cube.valid_fov_mask)

        fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
        for ax, img, title in (
            (axes[0], raw_img, f"Raw .ibw Current (V = {bv:+.1f} V)"),
            (axes[1], aln_img, f"SpectroTrack-MCP Aligned & Destriped (V = {bv:+.1f} V)"),
        ):
            vmin, vmax = np.percentile(img, [2, 98])
            ax.imshow(img, cmap="inferno", vmin=vmin, vmax=vmax, extent=[0, cube.scan_size_nm, cube.scan_size_nm, 0])
            ax.set_xlabel("X (nm)")
            ax.set_ylabel("Y (nm)")
            ax.set_title(title, fontsize=10, fontweight="bold")

        # Overlay tracked defect circles + live reliability flag on aligned panel
        badge_parts = []
        for d in defects:
            row = d.tracking_table.iloc[idx]
            fl = str(row["reliability_flag"])
            col = FLAG_COLORS.get(fl, "#00ffcc")
            cy, cx = d.centroid_yx_nm
            circ = patches.Circle((cx, cy), d.radius_nm, fill=False, ec=col, lw=2.2, ls="-" if fl == "RELIABLE" else "--")
            axes[1].add_patch(circ)
            axes[1].text(cx, cy - d.radius_nm - 2.0, f"{d.defect_id}", color=col, ha="center", fontweight="bold", fontsize=9)
            badge_parts.append(f"{d.defect_id}: {fl}")

        fig.suptitle(" | ".join(badge_parts), fontsize=9.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        gif_frames.append(_fig_to_rgb(fig))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, gif_frames, duration=350, loop=0)
    print(f"[GIF] Saved {out_path} ({len(gif_frames)} frames)")


def make_active_agent_gif(out_path: Path) -> None:
    """GIF 2: Autonomous GP agent choosing biases #4 -> #12 on DTMicroscope Dataset 3."""
    frames, sdir = load_ibw_dataset(ROOT / "data" / "raw" / "Dataset 3", sweep_direction="pos_to_neg")
    proc, rail_a, noise_a, asinh_a = preprocess_all_frames(frames)
    shifts, _ = estimate_drift_multichannel_posegraph(proc, asinh_scale_a=asinh_a)
    cube = build_aligned_cube(proc, shifts, "Dataset 3", "MoS2", sdir, asinh_a, rail_a, noise_a)
    defects, _, _, _ = discover_and_segment_defects(cube)
    full_sp = extract_defect_spectrum(cube, defects[0])

    # Exact autonomous bias sequence chosen by our upgraded Option B agent on Dataset 3
    chosen_seq = [-2.0, 0.0, 1.0, 2.0, -0.6, 1.3, -1.0, 1.6, -1.3, 1.8, 0.7, -0.3]

    gif_frames = []
    for k in range(4, len(chosen_seq) + 1):
        sub_b = chosen_seq[:k]
        sub_sp_map, _ = _extract_subset_spectra(cube, defects, sub_b)
        asp = sub_sp_map[defects[0].defect_id]
        v = full_sp.bias_grid_v
        i_sub = np.interp(v, asp.bias_grid_v, asp.gp_i_def_a)
        rmse = float(np.sqrt(np.mean((i_sub - full_sp.gp_i_def_a) ** 2)) * 1e9)
        corr = float(np.corrcoef(i_sub, full_sp.gp_i_def_a)[0, 1])
        saved = 100.0 * (1.0 - k / 41.0)

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.plot(v, full_sp.gp_i_def_a * 1e9, color="#1f77b4", lw=2.3, label="Full 41-Bias Reference GP")
        ax.plot(asp.bias_grid_v, asp.gp_i_def_a * 1e9, "--", color="#dc2626", lw=2.1, label=f"Active GP Agent ({k}/41 Biases)")
        ax.fill_between(
            asp.bias_grid_v,
            (asp.gp_i_def_a - 1.96 * asp.gp_i_def_std_a) * 1e9,
            (asp.gp_i_def_a + 1.96 * asp.gp_i_def_std_a) * 1e9,
            color="#dc2626",
            alpha=0.18,
            label="95% GP Uncertainty",
        )
        y_pts = np.interp(sub_b, asp.bias_grid_v, asp.gp_i_def_a * 1e9)
        ax.scatter(sub_b[:-1], y_pts[:-1], color="#111827", s=40, zorder=5)
        ax.scatter([sub_b[-1]], [y_pts[-1]], color="#16a34a", s=95, edgecolor="black", zorder=6, label=f"Latest Pick: {sub_b[-1]:+.1f} V")
        ax.set_xlim(-2.1, 2.1)
        ax.set_ylim(-0.3, 1.9)
        ax.set_xlabel("Sample Bias (V)")
        ax.set_ylabel("Defect Current (nA)")
        ax.set_title(f"Autonomous DTMicroscope Agent — Step {k}/12 ({saved:.0f}% Time Saved | RMSE={rmse:.3f} nA | r={corr:.4f})", fontsize=9.8, fontweight="bold")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        gif_frames.append(_fig_to_rgb(fig))

    # Hold final frame longer for readability
    gif_frames.extend([gif_frames[-1]] * 4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, gif_frames, duration=1500, loop=0)
    print(f"[GIF] Saved {out_path} ({len(gif_frames)} frames)")


def main():
    anim_dir = ROOT / "outputs" / "animations"
    make_drift_before_after_gif(anim_dir / "drift_before_after_DS1.gif")
    make_active_agent_gif(anim_dir / "active_agent_sweep_DS3.gif")


if __name__ == "__main__":
    main()
