# Sparse STEM · Physical reader and notebook

[Repository overview](../README.md) · [Root commands](START-HERE.md) · [Archived CNN results](CNN-METHOD.md) · [Evidence guide](RELEASE.md)

**This guide runs the physical readers.** For the paper’s archived CNN timings and detection scores, run `python3 -IBS check_results.py` from the repository root. The demonstration below uses a separate method.

For a WSe₂ analyst with sampled intensities, **is filling the missing pixels worth the time?** This package reads the same positions in two ways. The direct path scores deviations from an estimated lattice using only measured pixels. The comparison path first reconstructs a periodic image, smooths local residuals and restores the measured intensities exactly. Both return candidate sites for review.

[Open the results](RESULTS.html) · [Executed notebook](Study.ipynb) · [Evidence and limits](science/README.md) · [Input contract](INPUTS.md)

## What to use

**Use the direct physical reader for a latency-sensitive comparison on a compatible, locally validated field.** On 48 simulated fields the optimized implementations took 38.83 versus 59.51 ms. The paired saving was 20.68 ms [20.42, 20.96]. Both met the illustrative 100 ms goal. These are warm software times. A separate 564-field simulation gave pooled F1 of 0.971 versus 0.967 at 20% sampling. The direct reader found 737 more sites while adding 350 false inspections across two correlated views. [Timing and inspection evidence](optimized/EVIDENCE.md)

**Check the inspection budget first.** With exactly 150 reviews per view, completion found 34 more sites on the 564-field panel. On a second panel repeated across 40 calibrations, completion also solved more affected fields on average under all five calibration rules. Forced lists cause false calls on intact fields. The choice depends on the cost of reviewing candidates and the need to return an empty list. [Calibration and single-site checks](science/READOUT.md)

**Do not interpret a silent output as proof that material is intact.** On 21 previously studied EMSeek simulations, these physical readers recovered only 28.6% and 19.1% of annotations. The stronger archived neural numbers belong to different algorithms. Nothing here establishes a minimum sampling rate, chemical identity, experimental dose saving or a safe instrument setting. [Source comparison](science/EMSEEK.md)

## Run the example

From the repository root, run `cd study` once. All commands below assume this working directory. Use a **new** output directory for each run. The commands use a Mac or Linux shell and CPython 3.12.12. The physical program needs only NumPy, SciPy and Pillow. Always create the temporary work folder first. If the [pinned packages](requirements.txt) are already available in your current environment, skip the virtual environment creation, activation and package installation. The commands after installation work offline.

~~~sh
WORK="$(mktemp -d)"
python3.12 -m venv "${WORK:?}/env"
. "${WORK:?}/env/bin/activate"
python -m pip install -r requirements.txt
python -m pip check
python -IB run.py verify
python -IB run.py demo --out "${WORK:?}/demo"
~~~

Open `$WORK/demo/report.html`. The report includes the sampled positions, reconstruction and a marked target from a **deterministic drawing**, followed by results from all five masks. The dense drawing and its 97 marked targets are an illustration. No EMSeek files or learned weights are needed. A constant field exercises the unsupported-input case in the tests and notebook.

For a direct-only replay, supply the saved 20% packet. The unsampled entries are NaN. The direct reader has no access to the original drawing or labels in this command.

~~~sh
python -IB run.py packet --field-id 1 --fraction 20 --arm direct \
  --input "${WORK:?}/demo/packet.npy" --out "${WORK:?}/direct.json"
python -IB run.py gates --fraction 20
python -IB run.py gates --inspect-gate 128
~~~

The [bundled 20% example](example/README.md) returns 99 direct candidates and 98 with completion. The optional optimized subtool uses a different analytical drawing with 132 and 131 candidates. Verify parity on identical packets. The gate check reports whether the calibrated rule can issue exactly one site. Both shipped 20% gates permit that in principle. The shipped 15% completion gate does not. A separate 20% Max96 study also hit this limitation, placing the correct location first on 360 of 384 views but passing zero of 192 singleton fields. The check changes no decision. [Separate study](evidence/recovery/README.md)

## Choose an input

| Task | Route |
|---|---|
| Read recorded sparse samples | `python -IB run.py packet` with a float32 NumPy packet or `x,y,value` CSV and its original mask. [Formats and statuses](INPUTS.md) |
| Compare on your own labeled full images | `python -IB run.py benchmark` with a grouped manifest. Evaluation labels open only after the predictions are sealed. |
| Reproduce the physical EMSeek comparison | `python -IB run.py emseek` with your own unmodified public files for IDs 87–107. The [input guide](INPUTS.md) gives the exact layout. |
| Inspect the archived CNN protocol | [Input masks, architecture, split and calibration](CNN-METHOD.md). The archived fit has no bundled training tools, checkpoints or Fourier training path. |

For every issued list the positions are suggestions. **Withhold interpretation** if the data are incompatible, the fit is unsupported, the contrast or geometry is uncertain, or independent blanks and positive controls have not been checked. A successful program exit can include a scientific refusal. Always read each arm's status.

## Optional accelerated 20% readout

Use a trusted C++17 compiler on the current machine. Both arms use the same recorded support. A near tie or ambiguous cutoff can trigger the reference calculation. The timing study charged eight direct fallbacks in 384 attempts. Other fractions use the Python reference implementation.

~~~sh
python -IB run.py compile --out "${WORK:?}/native"
python -IB run.py verify --library "${WORK:?}/native"
python -IB run.py packet --field-id 1 --fraction 20 --arm both \
  --input "${WORK:?}/demo/packet.npy" --library "${WORK:?}/native" --out "${WORK:?}/fast.json"
python -IBS optimized/evidence.py --review-ms 30
~~~

The single-packet command isolates compiled processing in a subprocess. Its end-to-end shell time includes startup and local temporary storage. The [optimized reader guide](optimized/README.md) covers checked batch processing and a timing illustration.

## Reproduce the notebook

[Study.ipynb](Study.ipynb) opens with archived CNN results. It next runs the analytical drawing through the separate physical readers, then checks stored physical comparisons. The saved outputs retain their original execution numbers (1, 7, 2–6) because the archived CNN table was moved to the beginning. A fresh run numbers cells in order. It does not regenerate the research panels. For CPython 3.12 use [the notebook environment](requirements-notebook-312.txt) in a fresh virtual environment. The original saved execution used the [separate CPython 3.14 environment](requirements-notebook.txt). Choose one environment and execute with its kernel.

~~~sh
NOTEBOOK_WORK="$(mktemp -d)"
python3.12 -m venv "${NOTEBOOK_WORK:?}/notebook-env"
. "${NOTEBOOK_WORK:?}/notebook-env/bin/activate"
python -m pip install -r requirements-notebook-312.txt
python -IB execute_study.py --out "${NOTEBOOK_WORK:?}/rechecked.ipynb"
~~~

The helper uses the active interpreter and a temporary local kernel. It clears stored outputs in memory, then compares the fresh results with the saved reference. For interactive work, keep a copy beside the other files in `study/`. See [verification scope](VERIFICATION.md) and [statistical limits](STATISTICS.md).

[Challenge requirements](CHALLENGE.md) · [Prior work](PRIOR-WORK.md) · [Contributors, sources and notices](ATTRIBUTION.md) · [Research contributions](../CONTRIBUTIONS.md)
