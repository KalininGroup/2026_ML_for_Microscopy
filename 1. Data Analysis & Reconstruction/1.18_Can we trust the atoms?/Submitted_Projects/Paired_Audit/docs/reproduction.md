# Reproduce the measurements

Run all commands from the root of the extracted project. Code under `study/` implements the original [frozen protocol](protocol.md). Utilities under `tools/`, `review/` and `supplement/` expose the data and add independent checks. The score does not depend on a hosted service.

## Choose a path

|Purpose|Command after installing dependencies|Network|Refit|
|---|---|---|---|
|Inspect the results|Open [review.html](../review.html) in a browser|None|No|
|Apply the localizer to one field|`python -m tools.measure`|None|No|
|Replay ten experimental fields|`python -m tools.demo`|None|No|
|Check the frozen ranking analyses and regenerate 20 raw CSVs to verify their hashes|`python -m tools.audit --export`|None|No|
|Build a complete download of the 20 raw and 3 smoothed prediction CSVs|`python -X utf8 -m tools.predictions`|None|No|
|Rebuild the main study and the two ParticleLocSeg comparisons|`python -m tools.workflow`|Public data or local copies|Yes|
|Include the slowest experimental transfer and its smoothing contrast|`python -m tools.workflow --with-wei`|Public data or local copies|Yes|

## Environment

The recorded fit used Python 3.13.7 on Windows x86-64, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and one thread per numerical library. The [pinned environment](../requirements.txt) also contains the import, test and viewer dependencies. CPU only. Start in an empty virtual environment.

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `. .venv/bin/activate` in a POSIX shell. If activation is unavailable, use `.venv\Scripts\python.exe` or `.venv/bin/python` in place of `python`. Use normal Python, with assertions enabled.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -X utf8 -m pytest -q tests
python -X utf8 -m tools.demo
python -X utf8 -m tools.audit --export
```

The example arrays are the ten public, converted ParticleLocSeg experimental images, with their approximate reference coordinates under CC BY 4.0. The sample demonstration runs the official two baselines, scores their CSVs, audits the 702 references and applies the saved readout to every field. It checks all five numerical rankings against the archive. Run `python -m tools.demo --out reproduction/smoke2` for another attempt.

The ranking audit checks the 29 vendor file digests, fit groups, split membership, individual assignments, all coverage points, point review counts and recorded decision. With `--export`, it regenerates each prediction file inside a temporary directory, verifies its SHA-256 and discards the temporary copy. It does not rerun inference. Use the full workflow for that.

## Get actual prediction files

[Download the prediction archive from Drive](https://drive.google.com/file/d/1m10GRb8Lyt9I8eBCvJZ791wSiJrx86mB/view?usp=drivesdk) or rebuild it locally with `python -X utf8 -m tools.predictions`. Drive may display a size warning. The published ZIP contains 23 CSV files, SHA-256 digests, a guide and attribution. It is 74,196,500 bytes with SHA-256 `7872fa51311e070807f5bc801ba24f5f72f370a1adf7a80a3beabac89219ef8c`. Compare individual CSV hashes if your ZIP implementation or compression library differs.

The repository includes [five example CSVs](../results/experimental/) and lossless numeric arrays for every evaluation set. To save any large prediction CSV for inspection or scoring, choose an unused filename.

```bash
python reproduce.py export results/test pixelflow predictions.csv
python reproduce.py export results/test patch plain.csv
python reproduce.py export results/test confidence raw.csv
python -X utf8 -m supplement.contrast test --extra extra --export gaussian.csv
```

Other ranking names are `stability` and `confidence_fit`. Replace `test` with `pilot`, `experimental` or `wei` for raw-detector rankings. The additional Gaussian contrast covers test, experimental and Wei. Exported files match the hashes recorded under `csv_checks.json` or `enhancement/summary.json`. To rescore e.g. the synthetic test export with the bundled starter after preparing the corresponding data, use

```bash
python -X utf8 -c "import bootstrap_paths; from atoms_challenge.run import evaluate; from pathlib import Path as P; evaluate(P('reproduction/full/data/ladder'),P('predictions.csv'),P('reproduction/rescored'),split='test',tolerance=2.)"
```

The [official format](../vendor/starter/docs/evaluation.md) uses `image_id,x,y,confidence,image_confidence`. Coordinates run right then down from a zero-based origin in pixels. All rows for an image have the same finite image score. An empty field has one row with blank coordinates. The scorer ranks whole fields by image score and breaks ties by image ID. Per-peak confidence supports a separate analysis.

## Rebuild from source data

```bash
python -m tools.workflow --with-wei --plan
python -m tools.workflow --with-wei --root reproduction/full
```

The first invocation prints the exact commands. The second runs them in isolated Python processes. It prepares the two Zenodo inputs, audits group identity, fits the pilot readouts once, tests the frozen arms, evaluates both experimental cohorts and runs the supplementary audits. It saves results in `reproduction/full/out`, supplementary files in `reproduction/full/extra` and a self-contained `reproduction/full/review.html`. The output root must be new. For an interrupted run, use `--plan` and run the remaining commands individually with their printed arguments. Preserve the completed pilot and its fitted file.

To use the original downloaded files offline, pass `--sources PATH` where PATH contains the filenames below. With verified, previously prepared data, use `--prepared PATH` instead. A prepared tree contains `experimental/`, `ladder/` and optionally `wei/` plus `raw/wei_atom.h5`. The prepared ladder must match the pinned content fingerprint. A new prepared tree is preferred for independent replication.

|Source and file|Bytes|SHA-256|
|---|---:|---|
|[Zenodo](https://doi.org/10.5281/zenodo.10887716) · `experimental_test_set.pkl`|1,329,340|`c11a23a3a7a8b0e3222383fa601888428cdbdcf9638855d3fadd3e17c5f61280`|
|[Zenodo](https://doi.org/10.5281/zenodo.10887716) · `simulated_SSIM_test_set.pkl`|1,052,906,581|`eecde97f5452d8772351fa18cd06f34bcc57911f3ca47ff95066319222444c58`|
|[Materials Data Facility](https://doi.org/10.18126/E73H-3W6N) · `wei_atom.h5`|233,921,879|`1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f`|

The loader checks the exact source bytes before conversion. It uses the starter's restricted reader for the two verified archives. Do not substitute an unverified pickle. The Wei checksum identifies the same public HDF5 snapshot audited by the starter. It is not a checksum attested by its authors. A catalog size of 234,937,363 bytes differed from the served file. Two downloads returned the pinned 233,921,879 bytes. Stop if your file differs. See [the upstream integrity notice](../vendor/starter/data/README.md#wei-integrity-notice).

**Planning resources.** The full download is about 1.29 GB. Allow several GB of temporary storage and memory, especially for dense Wei fields. Some perturbation match matrices need several GB. The reference PC used an Intel Core i9-7900X. The first run took 158.49 s for the 504-view pilot, including fit and checks, 943.71 s for the 4,596-view test and 4,121.47 s for the 94-field Wei rankings. The planned 10–20 minute pilot window had a 1,200 s stop and an early finish clause. Processing finished early, with all groups present. Downloads, plotting and separate checks are outside these times. Different BLAS builds and CPU loads can change timing or last-place digits.

## Independent checks

```bash
python -X utf8 -m tools.compare reproduction/full/out --stages pilot test experimental wei
python -X utf8 -m supplement.verify_features reproduction/full/data/ladder results reproduction/reverse-pilot.json --stage pilot --with-fit
python -X utf8 -m supplement.verify_features reproduction/full/data/ladder results reproduction/reverse-test.json --stage test
```

Use the four-stage comparison after a full run, or omit `wei` if it was skipped. The comparison reports exact prediction hashes, numeric arrays and summary differences with clock measurements excluded. Add `--strict` to exit nonzero on any difference. The [separate-environment replay](../extra/verification/fresh_replay.json) started from the local pre-fit commit with fresh source downloads. The [reverse-order check](../extra/verification/audit_test.json) reconstructs the features independently and runs images and perturbations in reverse order. All 346,733 held-out coordinates and assignments agreed. The maximum absolute score change was 1.11 × 10⁻¹⁵. This check is on the same observations and does not provide external validation.

The [release replay](../extra/verification/release_replay.json) records the digests of all 23 official-format CSVs checked against the archive. We repeated the 20 raw rankings from separate downloads in a second environment. We repeated the three Gaussian runs with the supplementary code, using the two prepared ParticleLocSeg inputs and a second Wei download. The [command-line replay](../extra/verification/cli_replay.json) also checks the additional ParticleLocSeg tables. On rebuilding the viewer, all 40 examples, labels and curves agreed. Only the 15 measured median times differed. These checks test repeatability on the same samples.

To verify a complete checkout, run `python -X utf8 -m tools.check_files`. This checks bytes against the root checksum list, including the report, media, code, input examples and archived outputs. It ignores unlisted files such as a local virtual environment. Verify the commit separately if authenticity matters.

## Verify the locked study

The original pre-fit Git commit is `a84017a044e4102ea8fc28505a77a67c5a0a32cd`. The two later local commits are `fec8df2c3335c2bb5d350973e2dcc5553aa1cc18` (supplemental design and analysis code) and `85d317da2134f01e74f741b452d67c23f74287ee` (faster optional CSV export). These record the order of local work. No independent time certification is claimed.

The [study bundle](study.bundle) and [supplemental bundle](supplement.bundle) contain separate public snapshots. Only the email line of the upstream PixelFlow citation and its entry in `vendor/sources.json` changed in each snapshot. All executable files and the frozen protocol match the historical objects byte for byte. The [manifest](snapshots.json) includes the old object identifiers for these two metadata files, the original commit records and the public snapshot identifiers.

```bash
python -X utf8 -m tools.verify_lock
```

With a local Git installation, this command imports the two bundles into a temporary bare repository, checks the public trees, reconstructs the historical tree identities using the two omitted object identifiers and verifies the commit hashes. It then compares the shipped study code, dependency pins, vendor files and protocol with the last public snapshot. The procedure works offline. It cannot certify the contents of the removed line or prove a wall-clock date.

## Scope of verification

`tools.audit` covers the raw rankings and their recorded decision. It does not certify every exploratory table. The `tools.predictions` command reconstructs all official-format CSVs from the arrays and checks the original SHA-256 digests, including the three smoothing exports. Its output is `reproduction/Trustworthy-Atoms-118-Predictions.zip`. Use a new destination with `--dest` if it already exists. The [supplement](../supplement/) and [workflow](../tools/workflow.py) regenerate the additional diagnostics.

An upstream temporary-file rename test could not run as written on the original Windows host. The released loader checks a separate streamed input path, including a real download and digest check. The project test suite is independent of the upstream platform-specific test.
