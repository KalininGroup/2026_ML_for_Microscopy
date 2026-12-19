"""Next-measurement recommendations for the unresolved features, with retrospective checks on existing data.

    python run_recommendations.py     (needs run_brass_pit.py and run_polymer_mech.py first; ~20 s)

Outputs -> results/recommendations/
    recommendations.csv / .json      one row per unresolved feature
    R01_eds_resolution_simulation.png  phase-classification accuracy near alpha/beta boundaries vs kV and pixel size
    R02_curve_vs_fire_crosscheck.png   independent force curves vs FIRE relative stiffness

No Bayesian optimisation or deep learning is used: the decisions here are between a handful of
instrument settings, and a direct simulation from measured data is simpler and auditable.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
from fsw import io, pitchem as P  # noqa: E402
from fsw.plotting import dump_json, plt, save  # noqa: E402

ROOT = Path(__file__).parent / "results"
OUT = ROOT / "recommendations"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261217)
B = json.loads((ROOT / "brass_pit" / "pit_chemistry.json").read_text(encoding="utf-8"))
Mj = json.loads((ROOT / "polymer_mech" / "mech_summary.json").read_text(encoding="utf-8"))
FD = np.load(ROOT / "brass_pit" / "figure_data.npz")
FM = np.load(ROOT / "brass_pit" / "frozen_masks.npz")
J: dict = {"random_seed": 20261217}
plt.rcParams.update({"font.size": 8})

# ----------------------------------------------------------------- R01: does finer EDS decide the phase next to a boundary?
# Proxy truth: BSD composition (28 nm pixels, calibrated to EDS Cu far from the pit) on FLAT brass outside the pit + buffer.
d = io.load_brass()
sf = d["sem_frame"]
px = sf.px * 2                                   # figure_data stores the BSD map at half resolution
cu = FD["bsd_cu"].astype(float)
excl = ndi.binary_dilation(FM["buffer"][::2, ::2] | FM["pit"][::2, ::2], iterations=int(1.0 / px))
truth_cu = np.clip(cu, 50, 75)
THR = B["phase_model"]["threshold_wt"]
truth = ndi.gaussian_filter(truth_cu, 0.05 / px) > THR       # phase at ~50 nm
bd = ndi.distance_transform_edt(truth) + ndi.distance_transform_edt(~truth)
near = (bd * px < 0.5) & ~excl & np.isfinite(cu)
noise0 = float(np.mean(B["phase_model"]["within_phase_sd_wt"]))   # wt% per 0.444 µm pixel at 0.5 s, 15 kV (measured scatter)
A_br, Z_br = 0.62 * 63.546 + 0.38 * 65.38, 0.62 * 29 + 0.38 * 30
rows = []
for kV, Ec, line in ((15, 8.98, "Cu/Zn K"), (10, 8.98, "Cu/Zn K"), (7, 0.95, "Cu/Zn L"), (5, 0.95, "Cu/Zn L")):
    R_um = P.kanaya_okayama_um(kV, A_br, Z_br, 8.5, Ec)
    sigma = max(R_um / 2.355, 0.02)                # ASSUMPTION: lateral X-ray source FWHM ~ ionisation range
    # ASSUMPTION: generated intensity ~ (U-1)^1.67 (U = kV/Ec); L-line counts are 2.9x K-line counts at 15 kV (measured
    # in the pit spectrum); noise ~ 1/sqrt(relative counts)
    # (Cu L and Zn L overlap closely, so L-line quantification is likely worse than this counting model implies)
    rel = ((kV / Ec - 1) / (15 / Ec - 1)) ** 1.67 * (2.9 if Ec < 2 else 1.0)
    nf = 1.0 / np.sqrt(rel)
    for pix in (0.444, 0.2, 0.1, 0.05):
        sm = ndi.gaussian_filter(truth_cu, sigma / px)
        k_ = max(int(round(pix / px)), 1)
        H_, W_ = (sm.shape[0] // k_) * k_, (sm.shape[1] // k_) * k_
        blk = sm[:H_, :W_].reshape(H_ // k_, k_, W_ // k_, k_).mean((1, 3))
        noise = noise0 * nf * (0.444 / pix)       # same dwell per pixel: counts scale with pixel area -> sd ~ 1/pixel size
        cls0 = np.kron(blk > THR, np.ones((k_, k_), bool))
        acc_nf = float(np.mean(cls0[near[:H_, :W_]] == truth[:H_, :W_][near[:H_, :W_]]))
        acc = []
        for _ in range(20):
            obs = blk + RNG.normal(0, noise, blk.shape)
            cls = np.kron(obs > THR, np.ones((k_, k_), bool))
            acc.append(np.mean(cls[near[:H_, :W_]] == truth[:H_, :W_][near[:H_, :W_]]))
        rows.append({"kV": kV, "line": line, "range_um (Kanaya-Okayama)": R_um, "source_sigma_um (assumed)": sigma, "pixel_um": pix,
                     "noise_wt_per_pixel (assumed scaling)": noise, "accuracy_within_0.5um_of_boundary": float(np.mean(acc)),
                     "accuracy_sd": float(np.std(acc)), "accuracy_noise_free (resolution limit)": acc_nf, "relative_counts_vs_15kV_K": float(rel),
                     "minutes_for_10x10um (0.5 s/px)": (10 / pix) ** 2 * 0.5 / 60})
J["eds_resolution_simulation"] = {"rows": rows, "truth": "BSD-composition phase map (28 nm), flat brass, pit +1 µm excluded",
                                  "n_pixels_scored": int(near.sum()),
                                  "assumptions": ["source FWHM ~ Kanaya-Okayama range", "noise from measured within-phase scatter at 15 kV, scaled by "
                                                  "1/sqrt(relative counts), counts ~ (U-1)^1.67 and L/K = 2.9 at 15 kV (measured)",
                                                  "dwell 0.5 s per pixel at every pixel size"]}
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for kV, mk in zip((15, 10, 7, 5), "osD^"):
    rr = [r for r in rows if r["kV"] == kV]
    ax[0].plot([r["pixel_um"] for r in rr], [r["accuracy_within_0.5um_of_boundary"] for r in rr], mk + "-",
               label=f"{kV} kV ({rr[0]['line']}, range {rr[0]['range_um (Kanaya-Okayama)']:.2f} µm)")
ax[0].set_xscale("log"); ax[0].invert_xaxis(); ax[0].axhline(0.5, color="0.6", lw=0.5)
ax[0].set_xlabel("EDS pixel size (µm)"); ax[0].set_ylabel("phase classification accuracy ≤0.5 µm from an α/β boundary")
ax[0].legend(frameon=False, fontsize=7)
for kV, mk in zip((15, 10, 7, 5), "osD^"):
    rr = [r for r in rows if r["kV"] == kV]
    ax[0].plot([r["pixel_um"] for r in rr], [r["accuracy_noise_free (resolution limit)"] for r in rr], mk + ":", alpha=0.6, color=f"C{(15, 10, 7, 5).index(kV)}")
ax[0].set_title("Simulated on the measured BSD phase map (flat brass, pit excluded)\nsolid: 0.5 s/px counting noise; dotted: noise-free resolution limit")
best = max(rows, key=lambda r: r["accuracy_within_0.5um_of_boundary"])
ax[1].scatter([r["minutes_for_10x10um (0.5 s/px)"] for r in rows], [r["accuracy_within_0.5um_of_boundary"] for r in rows],
              c=[r["kV"] for r in rows], cmap="viridis")
for r in rows:
    ax[1].text(r["minutes_for_10x10um (0.5 s/px)"], r["accuracy_within_0.5um_of_boundary"], f" {r['kV']}kV/{r['pixel_um']}", fontsize=6)
ax[1].set_xscale("log"); ax[1].set_xlabel("acquisition time for 10×10 µm (min, 0.5 s/px)"); ax[1].set_ylabel("accuracy")
ax[1].set_title("Cost vs information (assumptions in JSON)")
fig.tight_layout(); save(fig, OUT / "R01_eds_resolution_simulation.png", dpi=300)
J["eds_resolution_simulation"]["best_tradeoff"] = best

# ----------------------------------------------------------------- R02: do independent curves confirm the FIRE contrast?
cm = Mj["curves_on_fire_map"]
pre = [c for c in cm if c["phase_of_session"] == "before FIRE scan"]
soft = [c for c in pre if c["slope_app_mV_per_um"] < 40]; stiff = [c for c in pre if c["slope_app_mV_per_um"] >= 40]
slope_ratio = np.mean([c["slope_app_mV_per_um"] for c in soft]) / np.mean([c["slope_app_mV_per_um"] for c in stiff])
fire_ratio = np.exp(np.mean([c["fire_logS_at_curve"] for c in soft]) - np.mean([c["fire_logS_at_curve"] for c in stiff]))
J["curve_vs_fire"] = {"n_pre_FIRE_curves": len(pre), "soft_curves": [c["id"] for c in soft], "stiff_curves": [c["id"] for c in stiff],
                      "curve_slope_ratio_soft_over_stiff": float(slope_ratio), "fire_ratio_at_same_sites": float(fire_ratio),
                      "domain_level_fire_ratio": Mj["domains"]["stiffness_ratio_trace_median"],
                      "note": "slope ratio is a deflection/Z ratio, not a stiffness ratio; agreement in sign and order of magnitude is a "
                              "retrospective check that FIRE contrast is mechanical, not a calibration"}
fig, ax = plt.subplots(figsize=(5, 4))
for c in cm:
    col = "r" if c["slope_app_mV_per_um"] < 40 else ("C0" if c["phase_of_session"] == "before FIRE scan" else "0.6")
    ax.scatter(np.exp(c["fire_logS_at_curve"]) / 1000, c["slope_app_mV_per_um"], color=col, s=30)
    ax.text(np.exp(c["fire_logS_at_curve"]) / 1000, c["slope_app_mV_per_um"] + 1.5, str(c["id"]), fontsize=7)
ax.set_xlabel("FIRE stiffness at curve site (N/m, uncalibrated instrument output)"); ax.set_ylabel("curve contact slope (mV/µm)")
ax.set_title("Before FIRE (blue/red): curves and map agree.\nAfter SEM/EDS (grey): 5/8 sites FIRE-soft but contacts stiff", fontsize=8)
fig.tight_layout(); save(fig, OUT / "R02_curve_vs_fire_crosscheck.png", dpi=300)

# ----------------------------------------------------------------- recommendation table
pit = B["real_pit"]
mc = B["model_comparison"]["models"]
w7d = mc["M7 alpha-phase footprint + geometry + O-bearing surface film (H4+H3)"]["akaike_weight_diag"]
w7f = mc["M7 alpha-phase footprint + geometry + O-bearing surface film (H4+H3)"]["akaike_weight_full"]
sim15 = [r for r in rows if r["kV"] == 15 and r["pixel_um"] == 0.1][0]["accuracy_within_0.5um_of_boundary"]
sim5 = [r for r in rows if r["kV"] == 5 and r["pixel_um"] == 0.1][0]["accuracy_within_0.5um_of_boundary"]
nf15 = [r for r in rows if r["kV"] == 15 and r["pixel_um"] == 0.1][0]["accuracy_noise_free (resolution limit)"]
nf5 = [r for r in rows if r["kV"] == 5 and r["pixel_um"] == 0.1][0]["accuracy_noise_free (resolution limit)"]
REC = [
    {"feature": "Brass pit: phase under the pit (H2 Zn depletion vs H4 alpha grain)",
     "coordinates_um": "x 528.1, y -259.3 (pit 7.7 x 3.1 µm, SW-NE)",
     "question": "Is the pit floor alpha-phase brass (FCC) or Zn-depleted beta?",
     "current_evidence": f"pit Cu {pit['measured_wt']:.1f} wt% = alpha {B['phase_model']['alpha_wt']:.1f}; outside-inpainted {pit['expected_inpaint_wt']:.1f}; "
                         f"Akaike weight of alpha-footprint model {w7d:.2f} (independent noise) / {w7f:.2f} (full covariance)",
     "hypotheses": "H4 alpha grain along an alpha/beta boundary; H2 dezincified layer",
     "missing": "crystal phase under the pit; composition at < 0.2 µm lateral resolution; registration not anchored on the pit",
     "instrument": "EBSD (phase map FCC alpha vs BCC beta') on the FusionScope SEM if fitted, otherwise an external SEM-EBSD",
     "scan": "12 x 12 µm centred on the pit, 50 nm step (240 x 240), 20 kV, 70 deg tilt",
     "parameters": "phases Cu (Fm-3m) and CuZn beta' (Pm-3m); CI > 0.1; also collect 5 kV EDS map (L lines, O Ka) 10 x 10 µm, 0.1 µm pixel",
     "cost": "EBSD ~10-15 min acquisition (assumes ~100 patterns/s) + tilt; 5 kV EDS 10 x 10 µm at 0.1 µm, 0.5 s/px ~ 83 min (or 0.2 s/px ~ 33 min)",
     "expected_information_gain": f"EDS alone cannot decide it: simulated phase accuracy within 0.5 µm of a boundary at 0.1 µm pixels is {sim15:.2f} (15 kV) and {sim5:.2f} (5 kV, L lines) at 0.5 s/px, "
                                  f"noise-free limits {nf15:.2f} / {nf5:.2f}; EBSD gives phase directly at ~50 nm",
     "decision_criteria": "pit floor indexed FCC with the same orientation as the adjacent alpha -> H4; BCC under a Cu-rich (>70 wt%) surface at 5 kV -> H2",
     "confidence_limitations": "EBSD needs a deformation-free surface; the pit walls (slope p90 25 deg) shadow patterns at 70 deg tilt - orient the tilt axis along the pit"},
    {"feature": "Brass pit: O-bearing film",
     "coordinates_um": "same pit",
     "question": "Is the O excess an oxide/corrosion film or polishing residue, and how thick?",
     "current_evidence": f"O Ka peak/local continuum x{np.exp(B['placebo_tests']['log_ratio:O Ka peak/local continuum']['real']):.2f} vs same-phase brass, "
                         f"placebo z {B['placebo_tests']['log_ratio:O Ka peak/local continuum']['z']:.1f}; stays positive under all registration perturbations; no Si/Al/Cl/S excess",
     "hypotheses": "H3: thin Cu/Zn oxide in the pit; residue trapped in the pit",
     "missing": "surface-sensitive O signal; film thickness",
     "instrument": "low-kV EDS (3-5 kV) in the FusionScope; optionally Auger/XPS line scan",
     "scan": "line profile across the pit at 3, 5, 7 kV (k-ratio vs kV gives film thickness)",
     "parameters": "O Ka / Cu L ratio vs kV, 50 points per line, 2 s/point",
     "cost": "~10 min per kV (3 kV values, ~30 min)",
     "expected_information_gain": "film thickness from the kV dependence (thin film: O/Cu L rises steeply as kV falls)",
     "decision_criteria": "O/Cu L ratio increases > 2x from 7 to 3 kV -> surface film < 50 nm; flat -> bulk O-containing phase",
     "confidence_limitations": "absorption in the pit is geometry-dependent; compare against a flat alpha reference at each kV"},
    {"feature": "Brass EDS detector geometry",
     "coordinates_um": "whole field",
     "question": "Where is the EDS detector (azimuth/take-off)?",
     "current_evidence": f"INFERRED azimuth {B['slope_vs_xray_yield']['models']['log(total rate)']['facing_azimuth_deg']:.0f} ± "
                         f"{B['slope_vs_xray_yield']['models']['log(total rate)']['facing_azimuth_ci95_halfwidth_deg']:.0f} deg (field slopes) and "
                         f"{mc['M7 alpha-phase footprint + geometry + O-bearing surface film (H4+H3)']['best_azimuth_takeoff_deg_diag']} (pit ray trace)",
     "hypotheses": "-", "missing": "take-off and azimuth in metadata",
     "instrument": "vendor documentation / instrument configuration file; or a 0/10/20 deg tilt series on a flat Cu standard",
     "scan": "3 spectra per tilt", "parameters": "15 kV, 60 s live", "cost": "~15 min", "expected_information_gain": "turns the absorption model from a sensitivity scan into a prediction",
     "decision_criteria": "measured azimuth within the inferred CI validates the absorption analysis", "confidence_limitations": "-"},
    {"feature": "Polymer: absolute modulus",
     "coordinates_um": "FIRE field x -525.6..-503.6, y -69.8..-47.8",
     "question": "What are the Young's moduli of domains and matrix?",
     "current_evidence": f"NOT identifiable: S stored {Mj['force_curves']['stored_S_nm_per_mV']:.2f} > physical bound {Mj['force_curves']['S_upper_bound_nm_per_mV (approach, steepest curve)']:.2f} nm/mV; "
                         f"k spread x{Mj['spring_constant_estimates_hypothetical']['spread_factor']:.1f}; hypothetical matrix DMT modulus spans "
                         f"{Mj['force_curves']['hypothetical_E_dmt_span_orders_of_magnitude stiff (matrix-like) curves']:.1f} orders of magnitude",
     "hypotheses": "-", "missing": "k, S, R, FIRE peak force, FIRE transfer function, reference sample",
     "instrument": "FusionScope AFM (same probe), sapphire/Si reference, tip characteriser, PS-LDPE reference",
     "scan": "thermal tune; 10 curves on sapphire; tip-check image 1 x 1 µm; 20-50 curves co-located with FIRE pixels (10 domains, 10 matrix)",
     "parameters": "same trigger as FIRE peak force; DMT/JKR after Tabor check",
     "cost": "~1.5 h total (thermal 5 min, sapphire 10 min, tip check 15 min, reference 30 min, co-located curves 25 min)",
     "expected_information_gain": "absolute modulus with ~20-30 % uncertainty (R and model choice dominate)",
     "decision_criteria": "thermal and Sader k within 10 %; S < bound; reference recovered within 25 % -> accept moduli",
     "confidence_limitations": "the thesis comparison on PS-LDPE (QNM 57/4 MPa vs 2/0.1 GPa nominal) shows how far uncalibrated values can be off"},
    {"feature": "Polymer: post-SEM curves on FIRE-soft sites measured stiff",
     "coordinates_um": "curves 8, 11-14 (e.g. x -518.8, y -57.2)",
     "question": "Relocation error, or electron-beam modification of the LDPE-like domains?",
     "current_evidence": f"{Mj['curve_map_agreement']['after_SEM_curves_on_FIRE_soft_pixels']} post-SEM curve sites are FIRE-soft (chance p = "
                         f"{Mj['curve_map_agreement']['p_chance_at_least_that_many_on_soft (binomial)']:.4f}) but 0 soft contacts; pull-off x2.5-3",
     "hypotheses": "stage relocation error >= domain size; e-beam cross-linking / carbon contamination",
     "missing": "a FIRE map of the same area after SEM/EDS",
     "instrument": "FusionScope FIRE", "scan": "repeat FIRE 22 x 22 µm (or 5 x 5 µm around curves 8, 11-14), plus 5 curves on a never-irradiated area",
     "parameters": "identical FIRE settings (2.5 kHz, 0.1, setpoint 29.4 nm, 0.25 Hz)",
     "cost": "5 x 5 µm, 128 lines at 0.25 Hz ~ 9 min; full 500-line map ~ 33 min",
     "expected_information_gain": "separates a sample-damage effect (affects every correlative SEM->AFM workflow) from a navigation error",
     "decision_criteria": "domains still soft at the curve sites -> relocation error; domains stiffened / adhesion up only in the irradiated area -> e-beam modification",
     "confidence_limitations": "do mechanics before electron exposure in future sessions"},
    {"feature": "Polymer: tall domains appear softer",
     "coordinates_um": "domains with relief > 50 nm (domains.csv)",
     "question": "Is the low ratio of tall domains mechanical (thicker LDPE, less substrate) or a slope/contact artefact?",
     "current_evidence": f"ratio falls from ~0.3 (flat) to < 0.1 (relief > 100 nm); controlled ratio {Mj['topographic_control_domain_level']['controlled_ratio']:.2f}",
     "hypotheses": "finite-thickness / substrate effect; slope-dependent contact; tip convolution",
     "missing": "load-dependent data", "instrument": "FusionScope FIRE at two setpoints, or force volume",
     "scan": "3 tall + 3 flat domains, 2 x 2 µm each, 64 x 64 force volume", "parameters": "two trigger levels (x1, x2)",
     "cost": "~6 x 7 min = 45 min", "expected_information_gain": "slope artefact predicts load-independent ratio; thickness effect predicts load-dependent ratio",
     "decision_criteria": "ratio change > 20 % between loads -> substrate/thickness effect", "confidence_limitations": "requires calibrated k, S first"},
    {"feature": "Polymer: chemical identity of domains",
     "coordinates_um": "3 largest domains (eq. diameter > 1.5 µm, domains.csv)",
     "question": "Are the soft raised domains LDPE?",
     "current_evidence": "FIRE softer (100 % of domains), raised, lower adhesion, darker BSD; EDS carries no discriminating element",
     "hypotheses": "LDPE in PS (assigned); PS in LDPE (area fraction argues against); contamination",
     "missing": "vibrational spectroscopy", "instrument": "confocal Raman (100x/0.9) or AFM-IR / nano-FTIR",
     "scan": "point spectra on 3 domains + 3 matrix points", "parameters": "532 nm, < 1 mW (avoid burning PE), 3 x 30 s",
     "cost": "~30 min (external instrument)", "expected_information_gain": "PS 1001 cm-1 ring mode vs PE 1063/1130/1296/1440 cm-1 bands -> unambiguous",
     "decision_criteria": "PE bands without 1001 cm-1 inside domains -> LDPE confirmed", "confidence_limitations": "Raman spot ~0.5 µm: only the largest domains are resolvable"},
]
J["recommendations"] = REC
with open(OUT / "recommendations.csv", "w", newline="", encoding="utf-8") as f_:
    w_ = csv.DictWriter(f_, fieldnames=list(REC[0])); w_.writeheader(); w_.writerows(REC)
dump_json(J, OUT / "recommendations.json")
print("written", len(REC), "recommendations; best EDS trade-off", best)
print("curve vs FIRE", J["curve_vs_fire"])
for r in rows:
    print(r["kV"], r["pixel_um"], round(r["accuracy_within_0.5um_of_boundary"], 3), round(r["accuracy_noise_free (resolution limit)"], 3), round(r["source_sigma_um (assumed)"], 3), round(r["relative_counts_vs_15kV_K"], 3))
