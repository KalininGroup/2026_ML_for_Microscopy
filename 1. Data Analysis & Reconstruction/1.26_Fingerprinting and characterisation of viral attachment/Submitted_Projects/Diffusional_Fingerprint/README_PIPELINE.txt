SARS-CoV-2 surface-dynamics descriptor pipeline
Hackathon 2025 · packaged 2026-12-17

WHAT THIS IS
A length-matched trajectory-fingerprinting pipeline over the
SARS2_surface_dynamics_hackathon dataset (TrackMate v7.11.1 detection +
linking, DC-MSS state segmentation, both supplied with the dataset).
It aggregates per-track descriptors to one fingerprint row per well,
rescales them by well-to-well spread, and reports only differences that
survive both an imaging-day check and a window-size sweep.

CONTENTS
  sarsfp.py        loading, QC filter, run merging, per-well aggregation
  spotfp.py        per-localisation / per-track descriptors
  analyze.py       well table, contrasts, noise-floor estimator
  window_scan.py   window-size sensitivity sweep (W = 15..150)
  build_windows.py builds the per-window parquet caches
  figures.py       all figures
  main.py          entry point; writes out/REPORT.md and every CSV
  make_deck.py     builds the 18-slide PDF/PPTX summary
  dose_check.py    inoculum confound: NL63 dose pairs + dose-matched day contrast
  rconf_scan.py    post-hoc: confined-state confinement radius vs window, day,
                   cell line (writes fig9 + 3 CSVs)
  drift_check.py   per-movie common-mode motion vs the estimator's own noise
                   (writes fig10 + drift_per_movie.csv; --cached to redraw only)
  data/metadata/   the dataset's own design tables (wells, movies, experiments)
  out/             all generated results: CSVs, 10 figures, REPORT.md,
                   EXECUTIVE_SUMMARY.md, the slide deck (PDF + PPTX), and the
                   unsent draft email to the data owner

NOT INCLUDED
The derived parquet caches (data/*.parquet, ~143 MB). They regenerate from
the source dataset; they are not inputs.

TO RUN
Point DRIVE in sarsfp.py at the dataset root, then:
    python -I main.py
    python -I window_scan.py
    python -I rconf_scan.py
    python -I drift_check.py     # reads the raw spot tables, ~3 min
    python -I make_deck.py
Requires: pandas, numpy, pyarrow, matplotlib, scipy (+ python-pptx for the deck).

HOW THE DATA WERE TAKEN (confirmed by Dario Conca, 17 December 2026)
Nikon Ti2 in HiLo illumination, 20 ms exposure, focused on the APICAL surface
of a confluent monolayer; virus tracked just after inoculation. Membranes
there are flat, with at most slight actin-driven curvature, so projected
geometry does not produce apparent confinement. Particles stay within ~1 um in
z merely by remaining in focus, and membrane morphology CANNOT be
reconstructed from these data. 96-well plate: a well is an independent sample
and its name is only the plate position. All SARS-CoV-2 material is
UV-inactivated for biosafety, so the NL63 active/inactive pair is a control
for the UV procedure, not for infectivity. No brightfield or membrane channel,
hence no cell masks. No drift correction was applied.

KNOWN CAVEATS (see out/REPORT.md; out/EXECUTIVE_SUMMARY.md predates 17 Dec)
 - The virus comparison does not survive either robustness test:
   0 of 45 descriptor pairs are robust. The two Calu-3 days do not merely
   disagree in sign: 5 March shows a median 0.8 SD shift, 13 March 3.5 SD.
 - Inoculum dose is confounded with variant: every Wuhan well
   received 1.0 uL, every Omicron well 2.0-5.0 uL. Tested and demoted: matching
   dose across days shifts the day-1 contrast by 0.22 SD and changes no verdict
   (out/dose_matched_day_contrast.csv), and the NL63 5-vs-10 uL pairs show no
   consistent direction (out/dose_sensitivity_nl63.csv). Still a design flaw,
   but not the explanation for anything observed.
 - Uncorrected drift was measured, not assumed, and does not explain the day
   effect either. In 136 of 181 Calu-3 movies the common-mode path is smaller
   than the estimator's own sampling noise; where detectable it reaches a few um
   over a 50-60 s movie. 5 March shows MORE of it than 13 March, the wrong
   direction to manufacture that contrast (out/drift_per_movie.csv).
 - The one quantity the imaging day does not dominate is the confined-state
   confinement radius: 0.6-0.8 um, the same on both Calu-3 days and on LLC,
   6-10x above the localisation noise floor, day effect 0.36-0.88 within-day
   well spreads at every window (out/rconf_confined_scan.csv). It is POST-HOC:
   not one of the 15 screened descriptors, and deliberately excluded from the
   0-of-45 scoreboard. The virus contrast in it is null (<= 0.56 SD).
 - The acq_window column in the well tables is .first() over the well's
   movies, so a well holding both t0 and 30min is labelled with only one.
   Descriptors are unaffected (all movies are pooled); the label is not.
 - Still unexplained: the median single-frame step is 0.131 um on 5 March
   against 0.077 um on 13 March, across all conditions. Frame interval accounts
   for about 9 % of that. This is the open question for the data owner.
