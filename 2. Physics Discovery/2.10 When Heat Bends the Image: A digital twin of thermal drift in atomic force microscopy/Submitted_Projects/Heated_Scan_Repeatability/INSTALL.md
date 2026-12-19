# Run the thermal drift software

For a browser-only cold-ramp comparison, use [Check a CSV](operator/ramp.html). For the rest of the [operator workflows](operator/index.html), open [index.html](index.html) locally in a browser with JavaScript enabled. The interactive plots need no installation or server. Keep the directory tree intact. The software works offline with the included files and sends no instrument commands.

## Install Python dependencies

Use **64-bit CPython 3.12.12** to match the Apple silicon macOS reference environment. The [four direct dependencies](requirements.txt) are NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and Pillow 13.0.0. The [full plotting environment](background/twin/replay/software/requirements.txt) also pins transitive packages. For the marker reader alone, use [its two-package file](marker-reader/requirements.txt).

Run commands from the repository root. Keep the virtual environment outside the archive. Choose an unused environment directory.

**macOS or Linux**

```sh
python3.12 -m venv ../afm-env
. ../afm-env/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv ..\afm-env
..\afm-env\Scripts\Activate.ps1
```

**In the active environment**

```sh
python -V
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
```

Installation needs a package index or a local collection of compatible wheels. For a fully offline install, add `--no-index --find-links ../wheels` to the install command and include wheels for all dependencies. If PowerShell prevents activation, use `..\afm-env\Scripts\python.exe` in place of `python`. Linux and Windows remain unverified. Use Linux or WSL for POSIX-specific tooling.

## Run the packaged example

After installation, run `python3 -IB verify.py` for the quick checks. With the full environment active, choose a fresh output directory and run the [combined example](operator/run_full.py).

```sh
python3 operator/run_full.py --example --out scan-report
```

On Windows use the activated `python` in place of `python3`. The example generates a local report. To check existing records without generating a forward simulation, use the commands below instead.

## Check saved records

```sh
python -X utf8 -B marker-reader/study14.py --demo H
python -X utf8 -B marker-reader/verify14.py
python -X utf8 -IB background/twin/replay/verify.py
python -X utf8 -IB cycles/verify_saved.py cycles/repeat
python -X utf8 -IB registration/audit.py
python -X utf8 -IB calibration/audit.py
```

- The [marker reader](marker-reader/README-14B.md) should return `CHECK_REFERENCE` at 179.1 s on simulated packet H, with scores 2.52454 and 7.17949. Packet G should give `NO_CROSSING` after both looks. An alert requests an independent check. A quiet score cannot certify stability.
- The twin verifier checks two saved scans. The [cycle check](cycles/README.md) covers 3,601 waits per program. For the separate deterministic reset calculation, run `python -X utf8 -IB cycles/check_reset.py background/twin/replay/software`.
- The [registration audit](registration/README.md) returns a JSON summary. Both complete paths remain unsupported. The [calibration audit](calibration/README.md) should end in `PASS` for the archived calculations on 50 approaches from one recording. The audits check software and arithmetic. Instrument accuracy requires independent evidence.

## Run the forward model alone

```sh
python -X utf8 -IB background/twin/run.py demo --out heat-demo
```

This [forward model](background/twin/README.md) recomputes two simulated scans. Use a new output directory with an existing writable parent. Require `heat-demo/COMPLETE.sha256` before opening `heat-demo/review.html`. The reference RMS height errors are 2.832 and 3.515 nm. Floating-point details and plot rendering can vary across machines.

## If a check stops

- **Import failure.** Check `python -V` and `python -m pip check` in the same environment. Leave `-I` off the two marker commands because they import sibling modules. Do not use `-S` for numerical scripts or `-O` for verification.
- **Checksum or path failure.** Use an intact copy with original line endings. Keep the NPZ models, CSVs, binary calibration ranges, JSON receipts and nested manifests together. Restore missing or changed files from a trusted copy before retrying.
- **Refusal.** Marker exit code 2 means invalid arguments or rejected input. Check the [packet format and clock](marker-reader/INPUT-14B.md). Never interpret a rejected packet as a quiet scan. Published calibration curves and registration images use separate formats.
- **Platform differences.** The reference run used macOS. Embedded plots require no local font packages. Optional plot rebuilds can change fonts and image fingerprints. No TeX, Node.js or GPU is needed for the commands above.

See [third-party notices](THIRD-PARTY-NOTICES.md) for the recorded data, transformations and optional tools.
