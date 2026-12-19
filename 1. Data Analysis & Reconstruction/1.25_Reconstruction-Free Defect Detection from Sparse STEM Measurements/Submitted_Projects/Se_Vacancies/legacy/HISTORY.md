# Historical local checkpoints

These notes preserve earlier stages, not the current expanded-study result. Publication-status statements below describe those earlier checkpoints. See README.md for the current study.

# ML Hackathon 3 — Challenge 1.25

## Final local provisional study

The lattice-aware project is complete locally: [executed project notebook](project.ipynb), [two-page summary](deliverables/project-summary.pdf), [captioned two-minute silent demo](deliverables/project-demo.mp4), [complete results](results/lattice_comparison/report.md), and [label/source verification](research/label-verification.md). Nothing is published or submitted. Official masks, acquisition grouping/splits, chemical subtype names and physical calibration remain unresolved; no official result or independent-acquisition generalization is claimed.

The author dataset archive confirms two defect-related non-background RGB classes. The old bright-contrast detector mostly selected ordinary lattice peaks. The follow-up estimates a local periodic background from measured values, then detects observed deficits. Its matched comparator reconstructs actual intensity by nearest interpolation before deficit scoring. Both share background, observation hashes, uncertainty factor, threshold and NMS. The ideal lattice background is a physical model, not a completed actual defect image; dense numerical arrays are still used.

Five official full frames contain 739 supplied box targets. Frames 1-3 are development diagnostics; frames 4-5 are additional diagnostics under a frozen configuration, not an official test split. On those additional frames at 20.3125% sampling, direct scoring obtains precision 0.219, recall 0.764 and F1 0.340; nearest reconstruction then scoring obtains 0.135, 0.818 and 0.232. At the lowest budget both have low precision. Localization errors, false positives/misses, processing times, and all four budgets are reported. No threshold is selected from additional-frame labels.

```powershell
# Validate the saved results and build any missing local deliverables:
./complete_project.ps1

# Recreate data and all comparisons in this isolated Python 3.10 environment:
./fetch_data.ps1 -Lattice
./complete_project.ps1 -Recompute
```

`project.ipynb` runs the same PowerShell entry point for a smoke check, includes a switch to recompute both full sweeps, and executes controls and artifact verification. Independent checks cover source files, metric matching, saved errors, identical observations and NMS. Randomizing unobserved pixels leaves predictions/scores bitwise unchanged. Removing Bragg terms reduces direct matches from 64 to 1 on the frame-1 development smoke case. Final checks and checksums are recorded in `project-completion.json`. The demo is fully captioned and silent.

## Earlier baseline checkpoints

Development checkpoint: synthetic harness plus **real WSe2 diagnostics under provisional masks, without an official held-out split**. No challenge performance or minimum measurement budget is established. Real diagnostics use whole frames 1, 2 and 3, 447 supplied class-0 boxes, four saved sampling budgets and identical measured coordinates/values for both methods. No training, real-label threshold tuning, acquisition-ID inference or tiling is performed.

Real-data results: [results/real_diagnostic_sweep/report.md](results/real_diagnostic_sweep/report.md). The bright-contrast detectors fail to transfer reliably; the report includes false positives and misses, not just matched-point errors.

Real-data sources and unresolved settings: [research/search-findings.md](research/search-findings.md). The official challenge README, FSHNet sampling source, Hugging Face metadata/discussions, and current EMSeek demo repository were inspected. No challenge mask files or experimental split manifest was located. Hugging Face exposes only an aggregate `train` partition. Saved masks independently follow the reference's 8x8 block geometry but are explicitly **not official challenge masks**. The supplied boxes include both RGB annotation colors; biological subtype meanings remain unverified.

Validation completed: `run.ps1` exited 0; `run.ps1 -Sweep` produced ten paired result rows; the notebook builder exited 0 after selecting the Windows selector event loop. All four notebook code cells executed without cell errors. Saved failure-case visualization was inspected. Only one official image/annotation triplet was audited, not the complete corpus.

Real-data follow-up validation: `build_real_notebook.py` exited 0, with all four code cells executed and no cell errors. It invokes `run.ps1 -Real -Sweep` and checks its exit status. The sweep produces 24 metric rows (three frames x four budgets x two methods). `verify_real_artifacts.py` passed source integrity for nine files, exact per-block mask budgets and nesting, observed coordinate/value equality, NMS separation, and independent maximum-bipartite matching counts. Three triplets are now audited; the original paragraph above describes the earlier synthetic checkpoint. At 9.375%, direct detection matched 2/447 box centers with 5,566 false positives; reconstruction followed by detection matched 6/447 with 3,552 false positives. These are failed baseline diagnostics, not useful defect detection.

From this directory in PowerShell:

```powershell
# Existing isolated environment:
./run.ps1
./run.ps1 -Sweep
./.venv/Scripts/python.exe build_notebook.py
./fetch_data.ps1 -RealSweep
./run.ps1 -Real
./run.ps1 -Real -Sweep
./.venv/Scripts/python.exe build_real_notebook.py
./.venv/Scripts/python.exe verify_real_artifacts.py

# Recreate the environment on a new machine with Python 3.10:
py -3.10 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
./fetch_data.ps1
./run.ps1
```

`baseline.ipynb` runs the synthetic audit, smoke test and sweep. `real_baseline.ipynb` runs real-data diagnostics and reporting. Python files are top-to-bottom CPU scripts; notebooks call the same entry scripts. `results/` separates synthetic results, real smoke and real sweep. Saved measurements/predictions, coordinate/value hashes, metrics and failure overlays support audit. Reconstruction preserves the measured values exactly. Both detectors receive only measured values/coordinates. Annotations support format audit, metrics and figures only.

The fixed 10% mask contains 922 of 9,216 synthetic pixels. Both methods yield precision 1.0 and recall 1.0 on three targets; mean matched localization error is 1.412 px direct and 3.414 px reconstructed. The direct method took approximately 49 ms and the reconstruction comparator 11 ms in the first CLI smoke run. Later timings vary; these are single-run engineering timings, not performance benchmarks. At 1% both recall only one of three targets; reconstruction produces three extra false positives. Inspect `results/synthetic_sweep/cases_0.01.png` and `cases_0.1.png`.

Methods: direct measured-pixel local median contrast versus nearest-neighbour reconstruction and Gaussian background contrast, with fixed synthetic threshold and nonmaximum suppression. Matching is one-to-one minimum-cost assignment within a provisional 5 px tolerance. The methods differ in representation and detector; this is a simple pipeline comparison, not a controlled ablation isolating reconstruction. Sparse candidates must lie at observed coordinates. The synthetic bright blobs do not model WSe2 lattice defects or electron statistics.

Verified data: EMSeek revision `8f4a987c78af743098459e5d467f2c1b5f5c11b3`; 107 WSe2 images and matching box/mask filenames. Three official triplets are checked, hashed, and described in `data_audit.json`. `data_manifest.json` retains missing parent/acquisition/split fields as null. No invented acquisition IDs or arbitrary real-data split. No tiling until group provenance is resolved. Frames 1–3 are now diagnostic data and must not later be called untouched test data.

Remaining blockers: official predefined masks and exact sampling settings; parent-image/sequence mapping and official splits if available; WSe2 mask palette semantics. Component-to-box correspondence is checked for the three diagnostic frames. FSHNet's official 2021 sampler was read as reference evidence, without executing/importing its code or loading weights; code/weight reuse permissions remain unresolved. The reconstruction baseline here is nearest interpolation, not FSHNet. The TEM project contributed workflow ideas only.

See `challenge-notes.md` for official sources and verification limits. The challenge card was read in Miro's board search. The deadline/agenda details inherited from the originating session were not independently verified here. No publication, submission, outreach, or signup was performed. All project files are confined to this folder.
# December 15, 2026: additive recall attempt

Selected a multiscale sparse rescue on development frames 1-3, freezing its rule before previous frames 6-25 and fresh frames 26-35. It added 82 TP and 47 FP in previous diagnostics, and 37 TP and 19 FP in fresh diagnostics. Recall improved, but precision fell in both groups. The previous detector stays the default; the failed precision constraint is preserved as a provisional negative result. Harmonic comparison uses identical measurements and its unchanged development threshold. Verified 105 source checksums, 35 unique image files, 99 scored rows, additive core preservation and unmeasured-pixel isolation. Written PDF/HTML reports use Times New Roman 12 pt; public notebooks are cleared and data artifacts remain local.
