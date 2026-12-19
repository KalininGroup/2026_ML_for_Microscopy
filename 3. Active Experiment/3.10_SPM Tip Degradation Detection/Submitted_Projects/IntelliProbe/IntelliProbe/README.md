# IntelliProbe
## Challenge 3.10 — SPM Tip Degradation Detection

**Team IntelliProbe · University of Manchester**  
Sanket Jugade, Jaise Johnson
Contact: sanket.jugade@manchester.ac.uk

IntelliProbe detects changes in AFM tip condition from sequential height trace
and retrace rows, classifies the degradation mechanism, and estimates
compatible post-onset tip geometry. The onset alarm is causal; final
classification and reconstruction are produced at scan completion.

### Repository structure

```text
IntelliProbe/
├── README.md                # Installation and evaluation
├── requirements.txt         # Exact tested inference dependencies
├── run_intelliprobe.py        # Evaluation driver
├── detector.py               # Streaming detector interface
├── preflight.py              # Integrity and environment checks
├── src/                      # Internal feature, fusion and reconstruction modules
├── models/                   # 14 fitted weights, manifest, policy and verification
└── docs/                     # Methods and output reference
```

Only the evaluator entry points need to be run. Internal modules are not
standalone submissions; their filenames are retained for compatibility with
the validated implementation. Historical experiments, unused branches,
training caches and dataset-specific scripts are excluded from this release.

### Installation

Unzip the complete archive and open a terminal in the IntelliProbe directory.
Use Python 3.11 and the recorded dependency versions.

```bash
conda create -n intelliprobe python=3.11 pip -y
conda activate intelliprobe
python -m pip install -r requirements.txt
python preflight.py --smoke
```

The preflight validates all weights, checks installed versions, loads the
estimators and runs 32 illustrative rows. This is a functionality check, not
an accuracy measurement. Only deserialize model files from trusted sources.
CPU inference is supported; no GPU or Metal device is required. Numba is an
optional accelerator; the BTR implementation includes a NumPy fallback.
Versions were tested on macOS ARM64; cross-platform numerical parity has not
been independently established. If the exact wheels are unavailable, use
an environment compatible with the recorded package versions.

### Evaluation

Obtain the organiser's authorised challenge package containing
`code/evaluation/row_container.py` and scan data. Run:

```bash
python -u run_intelliprobe.py --challenge "/path/to/challenge" --out predictions.csv
```

The default grading manifest is `data/blind_test/manifest.json`. If the
organiser distributes scans elsewhere, pass their paths explicitly:

```bash
python -u run_intelliprobe.py --challenge "/path/to/challenge"   --manifest "/path/to/blind/manifest.json"   --scans "/path/to/blind/scans" --out predictions.csv
```

The driver expects 50 unique organiser scans. It reads only acquired rows
and checkpoints completed scans. Resume an interrupted run with the same
command plus `--resume`. For a practice test using the supplied validation
package (not grading predictions):

```bash
python -u run_intelliprobe.py --challenge "/path/to/challenge" --practice --limit 1 --out practice_one.csv
```

Remove `--limit 1` to replay all 50 labelled practice scans. Keep the
submitted cumulative alarm policy fixed on grading data.

### Streaming interface

`from detector import Detector, BASE_THRESHOLD`

Construct `Detector(info)` using scan metadata (`pixel_size_nm`,
`n_lines`, `n_columns`). Supply trace and retrace as finite length-1024
arrays to `step(y, trace, retrace)`, with sequential zero-based row indices.
The return value is the causal alarm score and five class probabilities.
Call `finalize()` after the last row. Supported scans are 1024 × 1024 at
1 or 5 nm per pixel. The included driver is the validated organiser interface.

Classes: 0 clean, 1 gradual blunting, 2 abrupt fracture, 3 double tip,
4 debris pickup. Common threshold: 0.9181191998381129. The alarm score is
threshold-compatible evidence, not a calibrated posterior probability.

### Output and validation

The driver writes `predictions.csv`, per-scan geometry and line-score NPZ
files, and a human-readable evidence export. See [output reference](docs/OUTPUTS.md)
and [methodology](docs/METHODS.md).

On the 50 organiser-provided validation scans, the selected configuration
gave 74% alarm-coupled classification (76% independent argmax),
33/40 post-onset detections, zero premature alarms, zero false alarms on
10 clean scans, and mean/median delays of 81.4/39 lines among detected
events. The validation set informed development; this is not a blind grading
result. Live instrument integration and perpendicular-scan acquisition
remain future work. Estimated tip envelopes are conditional on observed
sample morphology and are not unique ground-truth tip shapes.

The fitted models are self-contained and do not require the training datasets
or cached validation predictions. The model manifest records the exact
weight checksums and original tested versions; the verification record
documents the completed practice parity check before packaging.

For repository hosting, preserve all files in `models/`. The archive is
large; use the host's approved release or large-file distribution mechanism
if necessary.
