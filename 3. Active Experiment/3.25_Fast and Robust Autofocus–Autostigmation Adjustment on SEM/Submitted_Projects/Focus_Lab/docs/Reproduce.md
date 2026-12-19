# Reproduce the frozen 3.25 study

Start at the repository root with Python 3.12. Use a standard Git checkout or extract the entire source ZIP. Keep the saved arrays and newline conventions intact. The verifier uses the standard library. The controller replay needs the packages pinned in [focus/requirements.txt](../focus/requirements.txt).

~~~sh
python -I -B verify_release.py
python -I -B app/build.py
python -I -B focus/check.py --paths
python -I -B focus/compare.py
python -I -B focus/stability.py
~~~

The first command verifies the recorded file hashes and recomputes headline rates. The second reconstructs the HTML using the embedded image and path caches plus the CSV files. The next two check 152,076 date-split controller paths and 152,076 archived PPO paths. The last reports training sensitivity. These checks do not refit models.

## Rerun the saved policies

In a Python 3.12 virtual environment, run the following from the root.

~~~sh
python -m pip install -r focus/requirements.txt
python -I -B focus/reproduce.py --volume vol_14 --start 2 0 0
python -I -B focus/reproduce.py --volume all --rule agreement --seed 325
python -I -B focus/reproduce.py --volume all --rule agreement --seed 326
python -I -B focus/reproduce.py --volume all --rule agreement --seed 327
python -I -B replay_returns.py --volume vol_32
python -I -B replay_returns.py --volume all
~~~

The first example finishes in 13 requests. Agreement uses the held-out date by default. Exact volume means at 25 images round to 84.33%, 84.28% and 84.10% for these seeds. Average the unrounded means to obtain 84.24%. The [training guide](../focus/analysis/Methods.md) covers the earlier model fits, raw feature checks and a separate end-to-end rerun. Use the three-seed tables in [Robustness 325](../studies/Robustness%20325/stop.csv) for 20 and 25. Other image caps can have different seed coverage.

The return replay uses the saved PPO actions and multiscale features. It reconstructs the intervention and checks every changed path plus the equal-cost control against the archive. The default checks one volume. The all-volume command checks 40 volumes, three seeds, two caps and three reserve sizes. Use `--workers 1` on a small computer. No PPO checkpoint, live microscope, cloud account or GPU is required for these checks.

## Earlier full-grid comparison

Use [the full-grid protocol and commands](../native/README.md) for the learned controller, raw-image replay, matched comparisons and upstream benchmarks. The following instructions cover the separate historical experiments.

## Historical Travel Limits experiments

## Judge workflow

Start at the extracted repository root with CPython 3.12. The two environments below have different purposes. For the viewer, install from the network once or use a prepared wheelhouse. No dataset download, model key or external service is needed for the default replay and checks. The [Windows lock](../lab_data/windows-py312.lock) records the viewer dependency versions.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -I -B check.py
.\.venv\Scripts\python.exe -I -B verify.py --full
.\.venv\Scripts\python.exe -I -B lab_data/test_app.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

With the environment active, `streamlit run app.py` starts the local server. At the default settings, request seven leaves the recorded window. Toggle the guard and compare requests with travel. Only vol_01 contains bundled images. The remaining 39 volumes provide trajectories. Set SEM_DATA to the extracted V1.0 folder for locally available original images. Synthetic frames in the RL replay appear as coordinates only.

The early benchmark and diagonal input hashes are checked by check.py. The main verifier checks the date splits and selected results, simulator records, original and repeated joint-probe receipts, cost accounting and numerical summaries. The full option also replays the restricted hybrid comparison and independently recomputes 5,120 diagonal examples. Run `python -I -B diagonal/verify.py --rerun` for full branch regeneration in a temporary directory. The [diagonal instructions](../diagonal/README.md) explain the archived CLI failure and its resolution. The [research log](../README.md#development-record) distinguishes prior work.

## Separate research environment

```powershell
py -3.12 -m venv .research
.\.research\Scripts\python.exe -m pip install -r research-requirements.txt
$env:SEM_DATA = 'C:\path\to\sem_fastgym_v1'
.\.research\Scripts\python.exe -I -B equal_tuning/prepare.py rebuilt.npz --compare equal_tuning/scores.npz
```

Replace the example path with the folder containing vol_01 to vol_40. Use the [dataset](https://doi.org/10.5281/zenodo.25042491) and [upstream instructions](../benchmark/screen/evidence/upstream/README.md). Follow [equal tuning](../equal_tuning/README.md) for all 28 tree fits on the cached features and [the separate RL bridge](../bridge/README.md) for fresh inference. Run research commands using the research Python and fresh outputs. Earlier preparation and training dependencies are recorded separately in the archived study directories.

For the [hero figure](hero.svg) use Python 3.12 with Matplotlib 3.11.2, NumPy and Pillow. After verifying the results, run `python -I -B docs/hero.py`. The output is a vector SVG and a 300 dpi PNG.

## Earlier eight-field pilot

For a one-minute tour download or clone the project and open [Compare.html](../benchmark/Compare.html) locally. The fixed example uses a hard travel limit. The setting changes the two summary tables underneath it. Switching the baseline selects the same 512 starts again.

## Read a single start

The key is the recorded field and the three initial offsets in the order shown in the CSV. Use [the notebook](../Paired_starts.ipynb) to trace these examples directly from JSONL files.

| Field and start | What to check | Source |
|---|---|---|
| 26 · (−4, 0, 4) | The actor timed out at 50 images. Retry succeeded at 25 and immediate reversal at 26. | [Field 26 logs](../benchmark/screen/pilot-run/vol_26) |
| 17 · (−4, −4, 4) | The actor timed out. Both ways of reacting to the block ended at the wrong stop. | [Field 17 logs](../benchmark/screen/pilot-run/vol_17) |

These examples were selected after scoring. [The full table](../benchmark/Paired%20outcomes.csv) includes unsuccessful runs and all unchanged outcomes. The controller does not receive the reference coordinates or true offsets.

## Replay the numbers

Run `python -I -B check.py` from the repository root with Python 3.12 to verify the evidence manifest, recompute trajectory statistics and test the comparisons in a temporary directory. The [notebook](../Paired_starts.ipynb) reads the archived logs from the repository root and needs only a Python kernel. To rebuild the figure with NumPy and Matplotlib, run `python docs/figure.py`.

| Study | Sampling and budget | What the check establishes |
|---|---|---|
| [Main pilot](../benchmark/screen/Pilot.md) | 64 starts per field, eight fields, four policies, two motion settings. Up to 50 acquisitions. | 4,096 recorded episodes with matched starts and identical actor outcomes in the default margin. |
| [Wider search](../benchmark/screen/sensitivity-results.json) | Same 512 starts under each setting. | 1,024 further episodes for the later classical comparator. |
| [Range study](../benchmark/evidence/sem/README.md) | Nested hard limits with a 25-image cap. | 21,952 recorded episodes for the earlier question. |

The pilot [configuration](../benchmark/screen/Pilot.json) uses seed 325. For fresh inference from the recorded volumes use the [full environment and source instructions](../benchmark/README.md). Keep generated outputs separate. The original weights and upstream MIT notices accompany the corresponding scripts. The source volumes are available from [Zenodo](https://doi.org/10.5281/zenodo.25042491).

## When would a wrong stop matter more?

The unmodified actor produced 134 timeouts and 28 wrong stops under a hard limit. Immediate reversal produced 45 timeouts and 33 wrong stops. If a timeout costs one unit, a wrong stop costs w units, and a correct stop costs zero, immediate reversal saves 89 − 5w units over the unmodified actor. The two tie at w = 17.8. The calculation ignores acquisition costs. We do not know a real operator's cost ratio. This sensitivity calculation was added after the pilot.
