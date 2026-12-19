# PED Ambiguity Lab

An evidence-aware **research prototype** for precession electron diffraction
(PED) indexing and near-metric a/c ambiguity. Developed for the aspirin
hackathon dataset of 664 TIFFs; not affiliated with or a clone of ASTAR.

## Release status — v0.1.2 (documentation revision)

This handoff freezes the scientific analysis at stage 28 and preserves the
existing portable application, manual review and display enhancement. No
neural model is included or claimed to have been trained.

- [Research handoff](docs/RESEARCH_HANDOFF.md): what was done, why, what improved and what remains unresolved.
- [Neural roadmap](docs/NEURAL_ROADMAP.md): a separate proposed learning experiment for selecting measured peaks.
- [Two-page judges summary (PDF)](docs/PED_Ambiguity_Judges_Summary.pdf) and [editable LaTeX source](docs/submission_overleaf/main.tex). The separate extended technical report is not bundled here because it contains an experimental image.

**The 29 historical preferences are conditional, not independently certified
correct labels.** Manual review improves control of the active measured set;
it did not resolve the illustrated Frame 1 ambiguity. No program behavior was
changed for this documentation revision.

## Quick start (Windows, Anaconda / VS Code)

Open the extracted PED-Ambiguity folder in VS Code. Open **Terminal → New
Terminal**. If you already have the aspirin conda environment, run in PowerShell:

    & "$env:USERPROFILE\anaconda3\envs\aspirin\python.exe" -m pip install -r requirements.txt
    $env:OPENBLAS_NUM_THREADS="1"
    $env:OMP_NUM_THREADS="1"
    & "$env:USERPROFILE\anaconda3\envs\aspirin\python.exe" -m pedambiguity serve --port 8765

Or in a normal Python 3.11+ environment:

    python -m pip install -e ".[blo,historical]"
    python -m pedambiguity serve --port 8765

Open **http://127.0.0.1:8765** in your browser (reuse the same tab; refresh
after restarting the server). No internet server, no GPU, no login.
Use a separate terminal to run other commands; stop using Ctrl+C or close
the serving terminal. If port 8765 is busy, choose another port.

### Guided workflow

1. Load individual grayscale TIFFs (multipage supported), a ZIP containing
   TIFFs, or a NanoMEGAS .blo file. Load one CIF.
2. Enter measured calibration (Å⁻¹/pixel), precession angle and accelerating
   voltage. Leave beam center empty only if auto-estimation is acceptable.
   Verify the cyan beam center cross visually.
3. Choose geometry-only, kinematic intensity or finite-beam dynamic screening.
   Geometry-only never selects A/C. Enable the A/C exchange only if the
   transformation is meaningful to the sample. Intensity models currently
   support full single-block CIFs with H/C/O and explicit symmetry operations;
   other elements receive geometry candidates and an unresolved branch.
4. Start with 4 patterns. Inspect the result. Set limit 0 for all patterns.
   Dynamic mode is computationally heavier; run a small test first.
5. Download frames.csv, observed_spots.csv, branch_evidence.json,
   manifest.json, summary.json. Images and results live in
   runs/<job-id>/output/; uploads remain local in runs/<job-id>/inputs/.

The viewer marks observed matched peaks in green and unmatched peaks in
gold. RMS position is in pixels; RMS log-intensity is held-out predictive
error. All A/B choices are internal conditional evidence. Unresolved is a
valid outcome. Do not use the candidate HKLs as verified quantitative
structure-refinement intensities.

### Example / CLI

Generate the clearly synthetic demo (no real crystal claimed):

    python examples/make_demo.py
    python -m pedambiguity run --cif examples/demo.cif --input examples/demo_tiffs.zip --output runs/demo --calibration 0.006 --voltage 200 --precession 1 --center 96.35 95.68 --mode kinematic --limit 2

For the actual challenge data, supply your authorized copy:

    python -m pedambiguity run --cif "data/aspirin.cif" --input "data/raw.zip" --output runs/aspirin --calibration 0.00583 --voltage 200 --precession 1 --mode kinematic --limit 4

**200 kV is an assumption** in the original study, not reported acquisition
metadata. Confirm your actual voltage before using the command for your data.
Use --mode dynamic for the reduced finite-beam ensemble. See --help.

## Scientific report and historical results

- docs/PED_Ambiguity_Judges_Summary.pdf — two-page submission summary.
- docs/RESEARCH_HANDOFF.md and docs/NEURAL_ROADMAP.md — methods, results and future experimental design.
- historical/ — original source code for steps 01–28 and summaries.
- Separate private reproduction archive — exact stage 28 snapshots and
  output files. Use the historical reproduction pathway, not the portable app,
  to recover the historical figures.

Historical original ambiguity cohort: 155 frames, 1,890 inequivalent observed
HKL pairs. Cumulative conditional evidence: 29 patterns, 554 quality-passed
original inequivalent spots (29.31%). Step 28 added 3 patterns / 84 spots.
Of the preceding 26 preferences, 19 reproduced under the new criterion and
7 were inconclusive. Independently verified labels: **0**. The aggregate is
conditional historical coverage; it is **not measured indexing accuracy**.

## Scope and validation

The fresh portable pipeline is not the historical Step 28 benchmark. Its
bounded orientation search, small PED ensemble, heuristic beam center,
finite model and relative intensity counts are exploratory. It does not
perform historical cross-frame calibration folds, full Step 28 null testing,
or automatic validated reciprocal calibration. For BLO, RosettaSciIO reads
8-bit patterns; proprietary variants and metadata corrections are not
guaranteed. BLO data are loaded eagerly (memory limit can matter for large
scans); ZIP TIFFs are processed one at a time. The software was tested in
Linux/Python 3.12, not Windows. The Windows commands are provided for use
with an existing conda installation. Use actual instrument metadata, avoid
publishing unvalidated assignments, and verify correspondence before analysis
across crystals.

Tests:

    python -m unittest discover -s tests -v

Verified: synthetic TIFF/ZIP, exact synthetic RosettaSciIO BLO roundtrip,
subpixel centroids, metric convention, no-information ambiguity null,
elastic finite-beam flux and end-to-end candidate indexing. Also tested four
real original TIFFs and a synthetic dynamic calculation; real BLO unavailable.
The software report includes these tests as functionality checks, not a
performance claim.

## GitHub handoff

Review the submitted report and author details. Keep all actual TIFFs, BLO
files, CCDC data, private benchmark inputs, generated runs and output
snapshots **out of a public repository unless permission is confirmed**.
Do not publish the separate private archive. This submission-code copy excludes the long manuscript with its experimental image, raw data, real CIF and private derived input snapshots. Verify rights to release source and aggregate results before posting publicly. The supplied .gitignore
helps but cannot grant permission. Review historical scripts for your
institution/project requirements. Confirm the software license; none is
chosen on your behalf.

From the extracted repository folder:

    git init
    git add .
    git status
    git commit -m "Initial PED ambiguity research prototype"
    git branch -M main

Create a repository on GitHub (private initially recommended), then use the
remote URL provided by GitHub, e.g. git remote add origin YOUR_REPOSITORY_URL
and git push -u origin main. No repository has been created or published
for you. CI workflow and CITATION.cff are provided.

## Main literature

The extended report (separate) contains full DOI-linked references for PED (Vincent & Midgley,
1994; Midgley & Eggeman, 2015), dynamical refinement (Palatinus et al., 2015),
electron factors (Peng et al., 1996), serial-crystallography ambiguity
(Brehm & Diederichs, 2014), PCA (Jolliffe & Cadima, 2016), assignment (Kuhn,
1955), orientation alignment (Kabsch, 1976), aspirin crystal data (CCDC
2164673; Muthusamy & Karuppannan, 2023) and RosettaSciIO BLO documentation. The neural roadmap adds Liu et al.
(BraggNN, 2022), Munshi et al. (FCU-Net, 2022), Genc & Silverstein (2025),
and Ronneberger et al. (U-Net, 2015). These are related methods, not results
of training on the aspirin dataset.

Developed with AI-assisted coding/documentation; validate before formal
submission. Acknowledgments, authorship, rights and license remain subject
to review.

## Manual spot review (v0.1.1)

After a batch completes, select a row in Pattern results and open **Manual
spot review**. Use **Select / deselect** to exclude or restore automatic
detections. **+ Add spot** marks a user proposal on the original detector
coordinates. **Re-index this frame** searches within four pixels of each
proposal for a real local maximum, fits its subpixel centroid using original
intensity pixels and requires SNR >= 3.0; rejected proposals remain in the
audit. Duplicate observations, edge regions and the direct-beam exclusion are
not accepted. Manual additions are not assigned HKLs by clicking; the same
orientation/indexing/scoring pipeline is rerun using the active observations.
The active set is capped at 150 spots.

The automatic table, original CSV files and batch counts remain unchanged.
Compare the original and revised metrics in the review panel. Download revised
spot candidates, preview and audit JSON, including excluded IDs, click
coordinates, fit/rejection results and old/new metrics. Each revision is stored
under runs/<job>/output/manual/<frame>/<revision>/; the most recent revision can
be reopened. A fresh orientation may relabel the branches; do not interpret A/B
labels across edits as absolute crystal axes. Editing guided by the outcome
is exploratory, not independent validation.

To preserve a finished batch after restarting the server, select it under
**Previous completed runs → Open completed run**. This requires the same project
folder and its original runs/inputs; incomplete runs cannot be reopened by this
feature. The UTF-8 HTML reading fix is included. No additional libraries needed.

## Image enhancement (v0.1.2)

In **Manual spot review**, open the **Image enhancement** controls beside the
selected frame. These are display-only; original TIFF/BLO pixels, measured
intensities and automatic indexing results remain untouched. The displayed
image is calculated from the original detector values, not from the previous
8-bit preview. No resampling or artificial reflection synthesis occurs.

- Black and white level control the display clipping percentiles; lower white
  level reveals dimmer reflections but may saturate strong ones.
- Linear, logarithmic and asinh stretches plus gamma control dynamic range.
  Gamma below 1 brightens mid-level intensities.
- Gaussian smoothing (sigma 0–1.5 pixels) or 3×3 median can suppress visual noise;
  either can hide or broaden real features.
- Optional smooth-background subtraction (Gaussian sigma 8–32 px) is deliberately
  not enabled in the preset: it may create negative halos around intense spots,
  suppress broad features or highlight detector artifacts.
- Weak spots preset uses black 5th percentile, white 99.5th percentile, asinh,
  gamma 0.85, Gaussian sigma 0.7 px, no background subtraction.
- Compare original restores the unfiltered log preview without changing the
  enhancement settings. Show spot markers toggles overlays; reset view restores
  default contrast.
- Pick a visible reflection with Add spot. Re-indexing still fits and integrates
  its original measured pixels using the existing local SNR gate (3.0); the
  displayed enhancement is not accepted as evidence by itself. The actual
  displayed settings at submission are logged in the manual audit and restored
  when reopening the revision. Manual review remains exploratory.

The preset was tested on the experimental aspirin Frame 1. The same 59 observed
spots, 36 matches and A/B scores were retained when re-indexed without edits.
Visual enhancement is not a claim of increased detector resolution, higher
physical SNR, additional accepted reflections or resolved ambiguity.
