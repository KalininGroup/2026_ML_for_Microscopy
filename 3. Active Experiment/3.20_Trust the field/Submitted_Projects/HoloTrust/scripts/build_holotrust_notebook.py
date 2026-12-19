"""Build notebooks/02_trust_the_field.ipynb (run, then execute with nbclient)."""

import nbformat as nbf

REPO = "https://github.com/Alif1831/HoloTrust.git"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# HoloTrust: should we acquire another hologram, or a better reference?

Challenge 3.20 *Trust the field*. This notebook is the demonstration: confidence overlays, an acquisition replay, the held-out comparison against the fixed-frame controls, and the real vacuum-hologram check.

**Idea in one line.** Read the random detector noise from the hologram's own Fourier spectrum and push it through the exact reconstruction. From a single pair you then know the *precision* of the phase, its gradient and the measurement, which gives a frames forecast. If repeats scatter more than the budget allows, the error is not just detector noise. Because repeats cannot reveal a reference that is wrong the same way every time, an independent reference is checked before accepting.

Everything in the decision path is truth-free. Synthetic truth is only used by the evaluator, and it is kept apart from the experimental checks.""")

code(f"""# Setup: works in Colab (clones the repo) and in a local checkout.
import os, sys, subprocess, pathlib
REPO_URL = "{REPO}"
here = pathlib.Path.cwd()
root = next((p for p in [here, *here.parents] if (p / "src" / "holotrust").exists()), None)
if root is None:
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "HoloTrust"], check=True)
    root = pathlib.Path("HoloTrust").resolve()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(root)], check=True)
os.chdir(root)
sys.path.insert(0, str(root / "src"))
QUICK = True   # False re-runs the full held-out evaluation (~8 min on 4 cores)
print("repo:", root)""")

md("""## 1. Noise budget from one pair

The spectral noise floor is measured in Fourier bins that hold neither the centre band nor a sideband, near the carrier frequency. For Poisson counts the ratio of noise variance to mean intensity (the *noise gain*) should be 1. For a linear detector it is whatever the detector does. No calibration is needed.""")

code("""import numpy as np, json
from holo_challenge.synthetic import simulate
from holo_challenge.core import reconstruct, measurement
from holotrust.noise import pair_budget

o, r, truth = simulate(11, counts=50, visibility=0.35, pairs=48)
b = pair_budget(o[0], r[0], n_boot=24)
repeats = [measurement(reconstruct(a, c).phase) for a, c in zip(o, r)]
print(f"noise gain (Poisson -> 1):            {b.noise_gain_obj:.2f}")
print(f"sideband SNR:                         {b.sideband_snr:.1f}")
print(f"predicted measurement sd, ONE pair:   {b.sigma_measurement:.4f} rad")
print(f"observed sd over 48 repeats:          {np.std(repeats, ddof=1):.4f} rad")
need = int(np.ceil((1.96 * b.sigma_measurement / 0.03) ** 2))
print(f"frames forecast for +/-0.03 rad:      {need} pairs = {2*need} frames")""")

md("""## 2. Confidence overlay

Per-pixel phase sd and gradient RMS maps come from the same bootstrap. They are **pointwise detector-noise maps**, not simultaneous confidence bands or total uncertainty. The gradient is shown only where |grad| exceeds 3× its noise RMS, which is a display heuristic. The histogram checks the overlay against synthetic truth for this stationary scene: if the noise model holds, (estimate - truth)/sd is standard normal.""")

code("""from pathlib import Path
from IPython.display import Image, display
from holotrust import figures
figdir = Path("outputs/figures"); figdir.mkdir(parents=True, exist_ok=True)
figures.fig_overlay(figdir)
display(Image(str(figdir / "fig4_confidence_overlay.png"), width=1000))""")

md("""## 3. Replay demonstration: accept, stop, or flag

The policy looks after 2, 4, 8 and 16 pairs. At each look it either accepts (noise budget met, scatter consistent), continues (forecast within budget), or stops with a reason: `budget_unreachable` (save the remaining frames), `no_reliable_fringes`, or `nonstationary_more_frames_wont_help` (a trend or step that averaging cannot fix).""")

code("""from holotrust.twin import simulate_scene
from holotrust.decide import analyse_pair, replay
cases = {"noise-limited": dict(seed=31337, counts=50, visibility=0.35, fault="none"),
         "low dose":      dict(seed=31338, counts=5, visibility=0.35, fault="none"),
         "specimen drift":dict(seed=31354, counts=200, visibility=0.35, fault="specimen_drift")}
for name, kw in cases.items():
    ob, rf, tr, info = simulate_scene(kw.pop("seed"), **kw)
    recs = [analyse_pair(a, c, seed=i) for i, (a, c) in enumerate(zip(ob, rf))]
    final, hist = replay(recs)
    print(f"--- {name}")
    for h in hist:
        print(f"  after {h['pairs']:2d} pairs: {h['decision']:12s} {h['reason']:38s} est {h['estimate_rad']:+.3f} +/- {h['half_width_rad']:.3f}  forecast {h['forecast_pairs']} pairs")
    print(f"  truth (evaluator only): {measurement(tr):+.3f}")
figures.fig_replay(figdir)
display(Image(str(figdir / "fig5_replay.png"), width=1000))""")

md("""## 4. Held-out comparison with the fixed-frame controls

There are 350 test scenes (seeds from 10000, never used during development) across seven failure families: noise only, harmless fringe drift, bad frames, reference jitter, specimen drift, specimen change, and a persistent reference bias. All policies use the same reconstruction, aperture and spatial resolution, and every object and reference frame is charged. With `QUICK = True` the saved results are loaded.""")

code("""import pandas as pd, subprocess, sys
if not QUICK or not Path("outputs/test_rows.csv").exists():
    subprocess.run([sys.executable, "-m", "holotrust.evaluate", "--split", "test", "--scenes", "350" if not QUICK else "28", "--output", "outputs"], check=True)
summary = json.load(open("outputs/test_summary.json"))
cols = ["accepted_fraction", "good_accept_fraction", "wrong_accept_fraction_accepted", "interval_coverage_accepted", "accepted_mae_rad", "mean_total_frames", "frames_per_good_accept"]
cols += ["accepted_interval_coverage_fixable", "accepted_pixel_phase_coverage"]
display(pd.DataFrame({k: v for k, v in summary.items() if not k.startswith("_")}).T[cols].astype(float).round(3))
figures.fig_policies(pd.read_csv("outputs/test_rows.csv"), figdir)
display(Image(str(figdir / "fig2_policy_comparison.png"), width=1000))""")

md("""**Reading it.** The fixed controls accept everything, so more than half of what they report is wrong, and nothing says which half.

- **Against the official gate**, HoloTrust has similar observed wrong accepts (14 vs 13, wide uncertainty) and 13 more correct accepts, at 3.8× fewer frames per correct accept.
- **The gate with an added futility stop** (a stronger baseline suggested in an external review) closes much of that gap. The remaining gain from the single-pair forecast is about 1.4–1.6×.
- **Most of HoloTrust's wrong accepts come from persistent reference bias.** The independent-reference check removes 9 of them without losing any correct accept. The check helps any policy (`quality_gate_refcheck`, `gate_unadjusted_futility_refcheck`). With every policy checked, HoloTrust keeps a 1.37× frames-per-correct advantage over the strengthened gate.
- **At the stopped look, accepted intervals under-cover** (about 91.5% on fixable families for a nominal 95%). The look-corrected ablation is closer to nominal but accepts less. Both are reported, and nothing was retuned on the test set.""")

code("""h = json.load(open("outputs/headline.json"))
for name, c in h["paired_comparisons"].items():
    a, b = name.split("_vs_")
    print(f"{a} vs {b}:")
    print("   frames per correct, %s / %s: %.2f (95%% CI %.2f-%.2f)" % (b, a, *c["frames_per_good_ratio_b_over_a"]))
    print("   correct accepts, difference: %+d (CI %+.0f to %+.0f)" % tuple(c["good_accept_count_diff_a_minus_b"]))
    print("   wrong accepts, difference:   %+d (CI %+.0f to %+.0f)" % tuple(c["wrong_accept_count_diff_a_minus_b"]))
display(pd.DataFrame(h["fixed_n_calibration_fixable_snr_ok"]).T.round(3))""")

md("""The table above is uncertainty calibration at a fixed number of pairs (stationary scenes with usable fringes). The noise-budget interval is close to nominal 95% coverage and about half as wide as the starter's repeat-only t-interval at 4 pairs. That is why it can accept earlier.

## 5. Why did it fail? Truth-free diagnostics

These are good-signal scenes with all 16 pairs recorded. Excess scatter relative to the noise budget (Birge ratio) separates "noise as predicted" from "something else". A trend or step tells drift and specimen change (more frames won't help) apart from zero-mean jitter (more frames help, with a widened interval). A reference that is wrong in the same way in every frame produces no excess scatter, so repeats alone accept it with full confidence. An **independent reference** can reveal it: reconstructing reference against reference cancels the object exactly. The check (4 fresh frames, |z| > 3, declared in advance) flags 88% of these scenes and none of the stationary ones. It cannot tell which reference is right, and a bias shared by both stays invisible.""")

code("""# One biased-reference scene: precise, accepted by repeats alone, caught by an independent reference.
from holotrust.refcheck import reference_check
from holotrust.twin import simulate_fresh_references
kw = dict(counts=200, visibility=0.5, fault="reference_bias")
ob, rf, tr, _ = simulate_scene(20202, **kw)
recs = [analyse_pair(a, c, seed=i) for i, (a, c) in enumerate(zip(ob, rf))]
final, _ = replay(recs)
print(f"repeats only: {final['decision']} at {final['pairs']} pairs, {final['estimate_rad']:+.3f} +/- {final['half_width_rad']:.3f} rad;"
      f" truth {measurement(tr):+.3f} (evaluator only)")
rc = reference_check(rf, simulate_fresh_references(20202, **kw))
print(f"independent reference check: ref-vs-ref {rc['ref_vs_ref_rad']:+.3f} rad, z = {rc['z']:+.1f} ->",
      "reference_inconsistent: verify a field-free region or take a third reference" if rc["flag"] else "consistent")""")

code("""diag = pd.read_csv("outputs/diagnostics_by_fault.csv").set_index("fault")
display(diag.round(2))
display(Image(str(figdir / "fig3_failure_diagnostics.png"), width=650))""")

md("""## 6. Real data: does the noise budget transfer to an experimental detector?

These are the public HoloDenoiser vacuum pairs: 38 pairs, a 100× exposure range, counting and linear detectors. There is no ground truth and no repeats. Both holograms are vacuum, so after removing a plane, the scatter of the measurement across a 3×3 grid of blocks is noise plus any systematic structure. If the budget is right, observed ≈ predicted. A naive Poisson model (gain 1) is shown for contrast. Run `python -m holo_challenge.download` first (82 MB).""")

code("""if Path("data/public/manifest.json").exists():
    if not Path("outputs/experimental/vacuum_noise_budget.csv").exists():
        subprocess.run([sys.executable, "-m", "holotrust.experimental", "--n-boot", "8"], check=True)
    vac = pd.read_csv("outputs/experimental/vacuum_noise_budget.csv")
    display(vac.groupby("detector")[["noise_gain_obj", "ratio_observed_to_predicted"]].describe().round(2))
    display(Image(str(figdir / "fig1_noise_budget_calibration.png"), width=900))
    from holotrust.assess import assess, load
    m = json.load(open("data/public/manifest.json"))
    p = next(p for p in m["pairs"] if p["group"] == "Linear-dose10" and p["exposure_label"] == 0.1)
    rep, phase, bb = assess(load("data/public/" + p["object"]), load("data/public/" + p["reference"]))
    print(json.dumps({k: rep[k] for k in ("noise_gain_object", "sideband_snr", "measurement_sd_one_pair_rad", "pairs_forecast_for_tolerance", "verdict")}, indent=2))
else:
    print("Run `python -m holo_challenge.download` to enable the experimental check.")""")

md("""## Limitations (read before trusting a map)

- The noise budget covers random detector noise under approximately white local spectral noise. It does not cover fixed-pattern noise or within-frame drift. The scatter tests catch nonstationarity *between* frames.
- A reference bias shared by all available references is unidentifiable. The reference check missed 5 of 14 biased test scenes at low counts. A vacuum region near a magnetic specimen may hold real stray fields, so it is not automatically a zero-phase check.
- The forecast stop means "unlikely to reach certified precision under this noise model", not "impossible".
- The vacuum check tests noise scaling over 100× exposure on two detectors. It is not a test of decisions on a real specimen series. The public vacuum pairs are not repeated frames, as the challenge notes.
- Gradients are reported in rad/pixel. Turning them into magnetic or electric fields needs separation of the two contributions, calibration and geometry, which is not attempted here.""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/02_trust_the_field.ipynb")
print("written")
