"""Figures 2 to 4. Reads only results/, so it never recomputes a number."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "figure.dpi": 150})
EXT = [0, C.FOV_X_UM, 0, C.FOV_Y_UM]


def nb_n(ho):
    return ho["all_AFM_incl_time_resolved"]["n_test_pl_pixels"]


def main():
    R = json.load(open(os.path.join(C.RES, "results.json")))
    pl = np.load(os.path.join(C.DATA, "PL_brightness_ROI.npy")).astype(float)
    hr = np.load(os.path.join(C.RES, "pl_prediction_afm_resolution.npy"))
    sd = np.load(os.path.join(C.RES, "pl_prediction_sd.npy"))
    d = np.load(os.path.join(C.RES, "features.npz"))
    names = [str(s) for s in d["names"]]
    topo = d["X"][:, :, names.index("topo")] * 1e9       # nm
    shift = d["X"][:, :, names.index("shift")]
    tfp = d["X"][:, :, names.index("tfp")] * 1e6         # us

    # ---- fig2: inputs and the prediction --------------------------------
    fig, ax = plt.subplots(2, 3, figsize=(12.8, 6.2))
    panels = [
        (topo - topo.mean(), "AFM topography, 156 nm pixels", "height (nm)", "gray"),
        (shift, "trEFM frequency shift", "shift (Hz)", "viridis"),
        (tfp, "trEFM time to first peak", "tfp (us)", "cividis"),
        (pl, f"measured PL, 500 nm pixels ({C.PY}x{C.PX})", "counts", "magma"),
        (hr, f"predicted PL at AFM resolution ({C.NY}x{C.NX})", "counts", "magma"),
        (sd, "bootstrap sd of the prediction", "counts", "inferno"),
    ]
    for a, (im, t, cl, cm) in zip(ax.ravel(), panels):
        h = a.imshow(im, origin="lower", extent=EXT, cmap=cm, aspect="equal")
        a.set_title(t)
        a.set_xlabel("x (um)")
        a.set_ylabel("y (um)")
        plt.colorbar(h, ax=a, fraction=0.025, label=cl)
    v0, v1 = np.percentile(pl, [2, 98])
    ax[1, 0].images[0].set_clim(v0, v1)
    ax[1, 1].images[0].set_clim(v0, v1)
    fig.suptitle("Challenge 1.5: AFM channels, measured PL, and the AFM-resolution PL map")
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "fig2_inputs_and_prediction.png"))
    plt.close(fig)

    # ---- fig3: the evidence ---------------------------------------------
    fig, axg = plt.subplots(2, 3, figsize=(15.0, 8.0))
    ax = axg.ravel()
    ho = R["held_out_prediction"]
    order = [k for k in ["topography_only", "static_AFM_topo_shift",
                         "time_resolved_only", "baseline_quadratic_AFM",
                         "baseline_random_forest", "all_AFM_incl_time_resolved",
                         "baseline_mean_only", "baseline_spatial_interp_of_PL"]
             if k in ho and "loo_block_r2" in ho[k]]
    nice = {"topography_only": "topography only",
            "static_AFM_topo_shift": "static AFM",
            "time_resolved_only": "time-resolved only",
            "baseline_quadratic_AFM": "quadratic AFM",
            "baseline_random_forest": "random forest",
            "all_AFM_incl_time_resolved": "all AFM channels",
            "baseline_mean_only": "mean only (= 0)",
            "baseline_spatial_interp_of_PL": "PL interpolation (no AFM)"}
    vals = [ho[k]["loo_block_r2"] for k in order]
    cols = ["#e45756" if "AFM" in k or k == "topography_only" or k == "time_resolved_only"
            else "#9aa0a6" for k in order]
    b = ax[0].barh([nice[k] for k in order], vals, color=cols)
    nb = R["surrogate_null_at_organiser_offset"]
    ax[0].axvline(nb["p95_r2"], color="k", ls="--", lw=1,
                  label=f"95th pct of {nb['n_surrogates']} surrogates")
    ax[0].axvline(0, color="k", lw=0.8)
    ax[0].set_xlabel("leave-one-block-out $R^2$")
    ax[0].set_title("At the organiser registration, no AFM model\n"
                    f"beats the mean (n = {nb_n(ho)} PL pixels, 5 spatial blocks)")
    for r, v in zip(b, vals):
        ax[0].text(v + (0.02 if v >= 0 else -0.02), r.get_y() + r.get_height() / 2,
                   f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax[0].set_xlim(min(vals) - 0.25, max(vals) + 0.2)
    ax[0].legend(fontsize=7, loc="lower left")

    surf = np.load(os.path.join(C.RES, "registration_surface.npy"))
    rg = R["registration"]
    h = ax[1].imshow(surf, origin="lower", cmap="viridis", vmin=-6.0, vmax=surf.max(),
                     extent=[-2.25, 2.25, -2.25, 2.25])
    ax[1].plot(0, 0, "w+", ms=12, mew=2)
    ax[1].plot(rg["best_offset_pl_px"][1], rg["best_offset_pl_px"][0], "r.", ms=12)
    ax[1].set_xlabel("x offset (PL pixels, 500 nm each)")
    ax[1].set_ylabel("y offset (PL pixels)")
    mn = R["matched_null"]["raw_features"]["p_value_matched"]
    ax[1].set_title(f"Registration surface: best {rg['best_loo_r2']:+.3f} at "
                    f"({rg['best_offset_pl_px'][0]:+.1f}, {rg['best_offset_pl_px'][1]:+.1f})\n"
                    f"organiser offset (white +) {rg['loo_r2_at_organiser_offset']:+.3f}; "
                    f"search-corrected p between 0.01 and {mn:.2f}")
    plt.colorbar(h, ax=ax[1], fraction=0.045, label="held-out $R^2$ (clipped at -6)")

    wd = R["wald_protocol"]
    ax[2].bar(["full map", "detail only", "bicubic detail"],
              [wd["r2_full_pl_map"], wd["r2_of_detail"], 0.0],
              color=["#9aa0a6", "#e45756", "#9aa0a6"])
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_ylabel("$R^2$")
    ax[2].set_title("Wald protocol: fit at 1.0 um, test at 0.5 um\n"
                    f"detail correlation {wd['corr_of_detail']:+.3f} "
                    f"(n = {wd['n_pl_pixels']})")
    for i, v in enumerate([wd["r2_full_pl_map"], wd["r2_of_detail"], 0.0]):
        ax[2].text(i, v, f"{v:+.2f}", ha="center",
                   va="bottom" if v >= 0 else "top", fontsize=8)

    dd = R["carrier_diffusion_smoothing"]["rows"]
    ax[3].plot([r["diffusion_length_nm"] for r in dd],
               [r["loo_block_r2"] for r in dd], "o-", color="#e45756",
               label="held-out $R^2$")
    ax[3].plot([r["diffusion_length_nm"] for r in dd],
               [r["corr_hr_with_bicubic_upsample"] for r in dd], "s--",
               color="#4c78a8", label="map corr. with upsampled PL")
    ax[3].axhline(0, color="k", lw=0.8)
    ax[3].axvline(C.AFM_PX_NM, color="g", ls=":", label="AFM pixel, 156 nm")
    ax[3].set_xlabel("extra blur applied to the AFM channels (nm)")
    ax[3].set_ylabel("value")
    ax[3].set_title("What skill there is appears only after ~300 nm of extra\nblur; this cannot be told apart from a wider PSF")
    ax[3].legend(fontsize=7)
    ax[3].grid(alpha=0.3)

    rp = R["registration_plus_diffusion"]
    names5 = ["as supplied", "+ 250 nm\nregistration", "+ 300 nm\nsmoothing",
              "both"]
    v5 = [ho["all_AFM_incl_time_resolved"]["loo_block_r2"], rg["best_loo_r2"],
          R["carrier_diffusion_smoothing"]["best"]["loo_block_r2"],
          rp["best_loo_r2"]]
    ax[5].bar(names5, v5, color=["#9aa0a6", "#4c78a8", "#4c78a8", "#e45756"])
    ax[5].axhline(ho["baseline_spatial_interp_of_PL"]["loo_block_r2"], color="k",
                  ls="--", lw=1, label="PL interpolation, no AFM")
    ax[5].axhline(0, color="k", lw=0.8)
    ax[5].set_ylabel("held-out $R^2$")
    nst = R["matched_null"]["fully_matched_nested"]
    ax[5].set_title("Both settings were searched against this same score.\n"
                    "Nothing here survives a search-corrected matched null.")
    for i, v in enumerate(v5):
        ax[5].text(i, v, f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top",
                   fontsize=8)
    ax[5].legend(fontsize=7)
    ax[5].tick_params(axis="x", labelsize=8)

    sw = R["psf_sweep"]
    fws = sorted(int(k) for k in sw)
    ax[4].plot(fws, [sw[str(f)]["loo_block_r2"] for f in fws], "o-",
               color="#e45756", label="held-out $R^2$")
    ax[4].plot(fws, [sw[str(f)]["corr_with_fwhm450_map"] for f in fws], "s--",
               color="#4c78a8", label="corr. with the 450 nm map")
    ax[4].axvline(C.PSF_FWHM_NM_DEFAULT, color="k", ls=":", label="assumed 450 nm")
    ax[4].axhline(0, color="k", lw=0.8)
    ax[4].set_xlabel("assumed PSF FWHM (nm)")
    ax[4].set_ylabel("value")
    ax[4].set_title("Widening the assumed PSF acts the same way:\nmore blur, slightly less negative score")
    ax[4].legend(fontsize=7, loc="center right")
    ax[4].grid(alpha=0.3)
    fig.suptitle("The evidence: what the AFM-to-PL map passes and fails, and what fixes it",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "fig3_evidence.png"))
    plt.close(fig)

    # ---- fig4: what the extra resolution buys ----------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12.8, 3.8))
    from scipy.ndimage import zoom
    up = zoom(pl, (C.NY / C.PY, C.NX / C.PX), order=3)[:C.NY, :C.NX]
    h = ax[0].imshow(up, origin="lower", extent=EXT, cmap="magma")
    ax[0].set_title("bicubic upsample of the measured PL")
    plt.colorbar(h, ax=ax[0], fraction=0.025, label="counts")
    h = ax[1].imshow(hr - up, origin="lower", extent=EXT, cmap="coolwarm")
    ax[1].set_title("what the AFM adds (prediction minus bicubic)")
    plt.colorbar(h, ax=ax[1], fraction=0.025, label="counts")
    row = C.NY // 2
    xs = np.arange(C.NX) * C.AFM_PX_NM / 1000.0
    ax[2].plot(xs, up[row], label="bicubic", color="#9aa0a6")
    ax[2].plot(xs, hr[row], label="AFM prediction", color="#e45756")
    ax[2].fill_between(xs, hr[row] - sd[row], hr[row] + sd[row], color="#e45756",
                       alpha=0.25, label="bootstrap sd")
    ax[2].set_xlabel("x (um)")
    ax[2].set_ylabel("PL (counts)")
    ax[2].set_title(f"line profile at y = {row * C.AFM_PX_NM / 1000:.1f} um")
    ax[2].legend(fontsize=7)
    ax[2].grid(alpha=0.3)
    for a in ax[:2]:
        a.set_xlabel("x (um)")
        a.set_ylabel("y (um)")
    fig.suptitle("What the AFM adds to a smooth upsample is mostly pixel noise")
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "fig4_what_afm_adds.png"))
    plt.close(fig)
    print("wrote fig2, fig3, fig4")


def headline():
    """A two-panel version of the evidence, legible at slide size."""
    R = json.load(open(os.path.join(C.RES, "results.json")))
    ho = R["held_out_prediction"]
    rg = R["registration"]
    rp = R["registration_plus_diffusion"]
    surf = np.load(os.path.join(C.RES, "registration_surface.npy"))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 5.4))
    names5 = ["as supplied", "+ 250 nm\nregistration", "+ 300 nm\nsmoothing", "both"]
    v5 = [ho["all_AFM_incl_time_resolved"]["loo_block_r2"], rg["best_loo_r2"],
          R["carrier_diffusion_smoothing"]["best"]["loo_block_r2"], rp["best_loo_r2"]]
    ax[0].bar(names5, v5, color=["#9aa0a6", "#4c78a8", "#4c78a8", "#e45756"])
    ax[0].axhline(ho["baseline_spatial_interp_of_PL"]["loo_block_r2"], color="k",
                  ls="--", lw=1.2, label="interpolate the PL, no AFM (+0.061)")
    ax[0].axhline(0, color="k", lw=1.0)
    ax[0].set_ylabel("leave-one-block-out $R^2$", fontsize=11)
    nst = R["matched_null"]["fully_matched_nested"]
    ax[0].set_title("Held-out skill, n = 880 PL pixels, 5 spatial blocks\n"
                    "both improvements were searched against this same score",
                    fontsize=11)
    for i, v in enumerate(v5):
        ax[0].text(i, v, f"{v:+.3f}", ha="center", fontsize=11,
                   va="bottom" if v >= 0 else "top")
    ax[0].legend(fontsize=9, loc="lower right")
    ax[0].tick_params(labelsize=10)
    h = ax[1].imshow(surf, origin="lower", cmap="viridis", vmin=-6.0, vmax=surf.max(),
                     extent=[-2.25, 2.25, -2.25, 2.25])
    ax[1].plot(0, 0, "w+", ms=16, mew=3)
    ax[1].plot(rg["best_offset_pl_px"][1], rg["best_offset_pl_px"][0], "r.", ms=16)
    ax[1].set_xlabel("x offset (PL pixels of 500 nm)", fontsize=11)
    ax[1].set_ylabel("y offset (PL pixels)", fontsize=11)
    ax[1].set_title("Registration surface: supplied offset (white +)\n"
                    "against the optimum (red); search-corrected p = 0.29 to 0.01",
                    fontsize=11)
    plt.colorbar(h, ax=ax[1], fraction=0.045, label="held-out $R^2$ (clipped at -6)")
    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG, "fig5_headline.png"))
    plt.close(fig)
    print("wrote fig5")


if __name__ == "__main__":
    main()
    headline()
