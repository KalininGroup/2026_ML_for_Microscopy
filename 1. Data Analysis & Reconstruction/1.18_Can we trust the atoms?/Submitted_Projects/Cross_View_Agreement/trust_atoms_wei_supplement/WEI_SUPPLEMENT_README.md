# trust_atoms_wei_supplement — post-freeze Wei transfer evaluation

**Relation to the submission.** This is a separate, dated supplement (17 December 2026). The frozen v4 project
(FREEZE_MANIFEST.json SHA-256 `bc48798089c99f53e80d76dc8cfe73ebaa6a6d489e058f02bfc7997b2cf7e651`), the core package `trust_atoms_submission`
and the replication supplement are unchanged. The v4 README statement that Wei was not used remains true for v4.

**Read first:** `deliverables/WEI_ADDENDUM.pdf` (1 page).

## Headline (from `outputs/wei_eval/wei_results.json`)
- Detection transfers poorly: Gaussian-only F1 0.583 [0.494, 0.687], 53/94 images fail (F1 < 0.8).
- rho(Agreement, F1) = 0.63 [0.23, 0.91] -> pre-specified support criterion met.
- rho(official Gaussian confidence, F1) = 0.56 [0.19, 0.85]; paired difference 0.06 [-0.02, 0.15] -> Agreement not distinguishable from the official confidence.
- Failure rate among the 25% most-trusted images (24): Agreement 45.8%, official Gaussian 50.0%, random 56.4%.

## Order of work (all times UTC, 17 Dec 2026)
1. `config/wei_protocol.json` written and hashed (21:28:59) before import; `config/wei_protocol.sha256`.
2. `scripts/w01_import_wei.py` — official importer (unmodified), separate venv with h5py; `logs/w01_import.json` (integrity_ok).
3. `scripts/w02_metadata.py` — material/orientation strata; `data/wei_metadata.csv`, `logs/w02_metadata.json`.
4. `scripts/w03_overlay_check.py`, `scripts/w03b_overlay_zoom.py` — reference-only overlays before detection;
   `outputs/overlay_check/`, decision in `logs/w03_overlay_review.json` (0 flagged).
5. `scripts/w04_wei_eval.py` — frozen pipeline, hashes asserted, one-shot; `outputs/wei_eval/`, `logs/w04_run.log`.
   Run 1 stopped at the final CSV write (encoding) before any result was shown; see `deviations` in `wei_results.json`
   and `logs/w04_run1_*`. Detection output of both runs is byte-identical.

## Reproduce (distribution layout)
Extract the two zips side by side and download the Wei file next to them:

```
work/
  trust_atoms_submission/        from trust_atoms_submission.zip (frozen v4 project: src/, starter/, config/)
  trust_atoms_wei_supplement/    from trust_atoms_wei_supplement.zip (this folder)
  wei_atom.h5                    Wei et al., doi:10.18126/E73H-3W6N (CC BY 4.0), 233,921,879 bytes,
                                 SHA-256 1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f
```

Two Python environments are used: `PY_IMPORT` (Python 3.13 with numpy 2.3.4 and h5py 3.16.0; import only) and
`PY` (the core package environment, `trust_atoms_submission/requirements.txt`; no h5py needed). From
`work/trust_atoms_wei_supplement/` run:

```
PY_IMPORT -I -B scripts/w01_import_wei.py --core ../trust_atoms_submission --h5 ../wei_atom.h5 --out ../wei_repro/prepared --log ../wei_repro/w01_import.json
PY -I -B scripts/w04_wei_eval.py --core ../trust_atoms_submission --data ../wei_repro/prepared --out ../wei_repro/wei_eval --import-log ../wei_repro/w01_import.json
PY -I -B scripts/w05_compare.py ../wei_repro/wei_eval
```

`w01` checks the file hash and the 94-image / exclusion integrity gate. `w04` asserts the protocol hash and that the
core package's frozen files match freeze v4, then runs the frozen method (about 6 minutes) and refuses to overwrite an
existing output folder. `w05` byte-compares every CSV with the shipped `outputs/wei_eval` and compares
`wei_results.json` without run-specific fields (runtime, Python version); it prints `IDENTICAL` on success.
Optional: `PY_IMPORT -I -B scripts/w02_metadata.py --core ../trust_atoms_submission --h5 ../wei_atom.h5 --manifest ../wei_repro/prepared/manifest.csv --out-csv ../wei_repro/wei_metadata.csv --log ../wei_repro/w02_metadata.json`
regenerates `data/wei_metadata.csv`. The overlay scripts (`w03*`) document the pre-detection check and are not
needed to reproduce the results.

The prepared NPZ images are not redistributed; `w01` regenerates them. **Portability edit:** after the run, `w01`,
`w02` and `w04` gained the optional path arguments shown above (defaults are the original paths); the method code is
unchanged. The exact as-run versions are in `scripts/as_run/` with `SHA256SUMS.txt`.

## Integrity
`WEI_MANIFEST.json` lists the SHA-256 and size of every file in this folder.
