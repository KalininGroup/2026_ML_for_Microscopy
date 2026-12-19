# TEM-Insight — Scientific Reliability Upgrade

Physics-informed analysis of TEM images and cubic electron diffraction patterns.
Developed for the TEM-view Hackathon 2026.

## Application

- One shared upload for all applicable tools during a browser session.
- FFT and directional spectra; experimental raw-image CTF sector fit, always review-required.
- **Estimator-specific** legacy defocus bias correction. General manually supplied fit values
  are not silently clipped. Historical challenge clipping is an explicit opt-in.
- Original score below 0.4 or missing score requires review; out-of-challenge-range
  parameters are flagged separately. The astigmatism/defocus ratio is a caution only.
- Exact public challenge input fingerprints for calibration, not ground truth.
- Radial diffraction matching (Au, Si, SrTiO3), conditional wide lattice refinement, peak plots.
- Saved predictions, including byte-identical aliases and original CTF scores.
- Group-aware paired simulation validation and explicit limits on interpretation.
- Optional, public AI narrative; never in the numerical estimation path.

## Scientific evidence

Held-out simulations: 32 images from eight independent optical parameter groups.
Original versus corrected defocus MAE: 2.4878 and 1.8966 nm (23.8% reduction).
Seven of eight groups improved. Mean group improvement: 0.5911 nm
(exploratory 95% paired group-bootstrap interval 0.1506 to 0.8927 nm).
On this same dataset, the provisional score screen accepts 28/32 images
and detects four large-error images, all belonging to a single simulated group.
Accepted-case MAE is 0.2965 nm, conditional on screening. Threshold selection has
not been independently established. This is not experimental validation.
Historical benchmark columns are simulation metrics, not official challenge scores.
Dose-adaptive refitting was tested but did not improve on bias correction;
dose-adaptive superiority is not established.

## Reproduce and audit (without overwriting predictions.csv)

The historical 60-row CTF baseline is included, recovered from the previously saved CSV.
It contains fitted values, not the original image-acquisition code. The 60 CTF
predictions reproduce the saved submission within 1e-7, with zero field differences.
Original low-score cases: ctf-000, -001, -027, -041. The 92-row official-format saved
predictions.csv is unchanged. Ground truth is still hidden.

```bash
python generate_predictions.py
python generate_predictions.py --challenge-zip /path/to/TEM-view-hackathon-2026-main.zip
```

Alternatively pass --data-root pointing to the challenge-03 data directory. The script
writes a separate regenerated/ directory, row audit, differences and manifest.
The default diffraction method is the original geometric-centre classifier. The
historical gold refinement procedure is not fully documented; an experimental
--au-method radial111 is available for comparison, not automatic substitution.
A difference does not imply ground-truth error. Full 32-case diffraction
reproduction was not verified in the limited local runtime.

## Experimental centre benchmark (NOT enabled in production)

```bash
python benchmark_center_refinement.py
python benchmark_center_refinement.py --beam blocked --out-dir center_benchmark_blocked
```

The default 60 toy patterns test 3 materials, 4 shifts (0,2,5,8 pixels), 5 fresh draws,
a perturbed known lattice parameter, a [110] zone, rotation and Poisson noise.
Both methods use identical original detected peaks, classification and lattice-fit
functions. A strong direct beam provides a guarded initial centre; mutual opposite
pairs refine it. Unresolved direct beams fall back to the geometric centre. The
candidate has passed centre-only tests with ideal peak coordinates, not the
complete image-level benchmark. It is not enabled, even if a toy benchmark passes.
A wider test with missing spots, beam stops, distortion, camera lengths, low dose,
and independent experimental standards is required. Statistical comparisons are
paired on common usable cases and counts of lost/new usable cases are separate.

The stand-alone ctf_fit.py, lattice_fit.py, advanced_diffraction.py and
advanced_lattice_ui.py remain experimental/legacy tools. They are not used as
validated production estimators. Current diffraction uses geometric centre and
reference-informed radial shell fits. Border peaks, phase ambiguity, calibration
uncertainty and lack of diffraction truth remain limitations. No lattice-error
interval or inferred physical strain is claimed.

## Run locally

```bash
pip install -r requirements.txt
python -m unittest -v test_reliability
streamlit run app.py
```

All direct dependencies including Pillow are declared. Package versions are not
guessed or frozen from a different operating environment: capture the exact
working deployment versions with `python -m pip freeze > requirements-lock.txt`
after confirming the application works, then commit that lock separately.

Optional AI configuration: set ANTHROPIC_API_KEY privately in Streamlit Secrets.
Public visitors do not need an access code; they can explicitly request AI interpretation. AI_VISION_MODEL can override the default visual-review model;
AI_MODELS controls the JSON assistant choices. AI_DAILY_LIMIT controls the shared
in-process daily attempt budget (default 20; set to 0 to disable new AI requests). Session attempt limits and cooldown apply to both
AI routes; failed attempts can be manually retried, never silently repeated.
Do not commit secrets. Any visitor can use your API quota. Counters are process-local,
reset on restart, and are not a hard billing cap. Configure provider spending limits
before public use, and add stronger persistent abuse controls if traffic increases.

## Acknowledgments

Advanced-EM TEM-view Hackathon 2026, Challenge 03: Analysis Ground Truth.
https://github.com/Advanced-EM/TEM-view-hackathon-2026
