# Verification of the portable prototype

- Seven automated tests passed on Python 3.12.16 in the development environment:
  TIFF/ZIP, subpixel fit, reciprocal metric, null ambiguity, finite-beam model,
  synthetic BLO roundtrip and end-to-end indexing.
- The local HTTP interface was exercised with a real HTTP client: create job,
  upload synthetic TIFF and CIF, start, poll to completion, download CSV and PNG.
  One frame, 50 detected spots, one candidate indexing, unresolved A/C, zero errors.
- Two synthetic TIFFs returned 50 matched spots each; neither A/C branch was selected.
- A synthetic finite-beam run completed with an unresolved outcome.
- Four experimental TIFFs from the aspirin archive were processed with the
  portable kinematic mode: 222 detected spots, three candidate-indexed patterns,
  one conditional preference, three unresolved/not evaluable, zero errors.
- No experimental BLO, Windows runtime or independent accuracy ground truth
  was available. The portable program was not rerun on all 664 patterns.
- The historical 664-pattern benchmark results are a separate analysis.

## Manual spot review update (v0.1.1)

- Nine automated tests passed, including measured local centroid recovery,
  flat-signal/direct-beam rejection, exclusion, duplicate prevention, and
  immutable automatic baseline CSVs with a separately saved manual revision.
- HTTP smoke test on the real first aspirin TIFF: 59 detected, 36 matched;
  after deliberate exclusion of one detection, 58 active, 35 matched.
  A deliberate direct-beam click was rejected. The automatic CSV was byte-for-byte
  unchanged. After restarting the server, the completed run and manual audit
  reopened successfully. This is a functionality test, not a performance gain.
- JavaScript syntax check passed. Full visual browser automation was unavailable
  because the local Chromium executable was missing; Windows interaction awaits
  user testing.

## Display enhancement update (v0.1.2)

- 13 tests executed: 12 passed, synthetic BLO roundtrip skipped because the
  optional RosettaSciIO dependency was unavailable in this environment.
  The prior synthetic BLO roundtrip test passed in v0.1.1; reader code unchanged.
- New tests cover default preview equivalence, unchanged detector pixels and
  raw-pixel peak fitting, all filter/contrast combinations, image dimensions,
  constant frames, and invalid settings.
- HTTP routes tested with original aspirin Frame 1 (512×512 TIFF).
  Default and original unfiltered log previews identical; enhanced image different.
  Automatic CSVs byte-identical before/after; no-edit re-index retains 59 detections,
  36 matched, and all geometric and intensity RMS values. Display settings saved
  in manual audit. Experimental image comparison inspected.
- JS syntax checked with Node. Live browser slider interaction still requires
  user testing in Windows. No new external dependencies.

## Documentation handoff re-verification

- Re-executed all 13 automated tests on the unchanged v0.1.2 code: 12 passed,
  one skipped (optional RosettaSciIO BLO reader unavailable). No new
  experimental accuracy claim. Earlier passes and limitations are retained.
- Current report rebuilt and cross-checked against historical stage 28 summary
  and the user-reported Frame 1 manual review screenshot. The proposed neural
  approach is documentation only; no learned model or training test is included.
