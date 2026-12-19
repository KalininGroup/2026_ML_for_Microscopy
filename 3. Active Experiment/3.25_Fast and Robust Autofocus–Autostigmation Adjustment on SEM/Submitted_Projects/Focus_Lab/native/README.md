# Can learned focus corrections transfer to a new session?

[Step through the micrographs](Replay.html) · [Two-page report](../archive/narrated-video-2/Scientific%20summary.pdf) · [Narrated film](../archive/narrated-video-2/Project%20video.mp4) · [Frozen protocol](Protocol.md) · [Results by volume](reports/volumes.csv)

**Recommendation.** Compare controllers on a different acquisition date before deciding which one to use. On these data the strongest matched classical controller was more consistent under date transfer. We have no evidence for a blanket change to learned control.

## The comparison

An operator selected a reference setting for each recorded region. We score an exact stop when the controller issues STOP at that setting. The score does not measure optical quality independently. Each method starts at every recorded focus and stigmation setting, including the reference. Averaging the fraction within each volume gives each of the 40 regions equal weight.

| Policy | Exact at 25 | Exact at 50 | Mean requests at 25 |
|---|---:|---:|---:|
| Learned, five volume folds | 72.17% | 90.64% | 24.32 |
| Strongest matched classical at 25 | 59.51% | 84.44% | 23.34 |
| Learned, seven held-out dates | 58.38% | 78.87% | 24.21 |
| Learned without directional channels | 65.42% | 81.04% | 24.38 |
| Learned with one axis per command | 38.23% | 62.05% | 24.44 |
| One learned update followed by unit search | 72.42% | 83.97% | 22.68 |
| Quadratic using the same four-scale score | 31.68% | 66.91% | 23.41 |

The learned controller uses the first micrograph as a pivot. It makes positive and negative unit probes along focus and both stigmators. The difference between each observation and the pivot supplies 18 features. A neural network with hidden layers of 64 and 32 units predicts the corrective displacement. The joint interface clips each coordinate to two grid steps. A new image follows each movement. An update needs a set of paired responses. The algorithm can reuse earlier frames in the same episode. When a prediction rounds to zero, the pivot must match or exceed each probe's sharpness to trigger an immediate stop. Otherwise the controller switches to a unit search. See [policy](controller.py) and [training](signals.py).

The matched classical reference fits a local parabola to each control using the weakest-direction gradient energy. We chose the best of six fixed classical methods separately on each fold's training volumes. All five [selections](reports/selection.csv) picked this same controller. Its moves, probe geometry and request limits are available to the learned controller too. A single-axis controller pays for each intermediate image. Its trajectory can differ even with the same estimator.

## What changes the answer

* **Dates.** Compared with the selected classical controller, the main fit improved by 12.66 percentage points at 25. It improved on 32 of 40 volumes and five of seven dates. The seven-date paired sign-flip value was 0.0625. Dates share training data. This is descriptive. Holding out each date and retraining changed the difference to −1.13 points. The change could reflect optics, material, settings or other session differences.
* **Boundaries.** At 25, 56.90% of main-policy paths used at least one synthesized frame. Counting all such paths as failures yielded 33.51% versus 32.69%. The same comparison on interior starts, with synthetic extensions permitted, gave 76.77% versus 75.97%. These checks answer different questions. On the outer faces every one of the initial full stencils touched the extension. The simulator may supply a directional cue there. Even training on recorded frames alone cannot rule out that cue at inference.
* **Cost.** The learned method used 0.98 more requests at 25 and exited in 1.42% of runs, versus no exits for the strongest matched comparator. One learned correction was slightly more accurate and cheaper at 25. Repeated corrections helped more at 50. Grid movement is not calibrated time, dose or wear.
* **Training.** The main models used only interior training stencils. The five-fold augmentation variant includes synthetic neighbors. It reached 65.49% at 25. The two alternate network seeds reached 74.15% and 73.68%. All 32 fits reached the fixed limit of 70 epochs with convergence warnings. We made no extension or post-score selection. Each model archive contains its training IDs, weights, scaler and loss history.
* **Direction.** Removing directional channels cost 6.75 points under volume splitting. Separately, a low-frequency angular statistic on 11,072 symmetric recorded focus pairs pointed into the correct half-plane in 92.55% of cases after averaging by volume. Alignment used other dates. Error reached 75% on region 14. Symmetric focus labels are privileged, so this [optical test](optics.csv) is a diagnostic only. It cannot certify an autonomous controller.
* **Protocol.** The [frozen checks](reports/decision.json) passed against their specified comparators. The five-point, date and seed checks use the four-scale quadratic control. Its 31.68% is much weaker than 59.51%. The stronger comparison cleared the five-point threshold but missed six positive dates. The date refit and strict test also undermine a general superiority claim. The study is a reanalysis of previously inspected volumes.

## Upstream comparison

We also ran the released classical search implementations with their own movement and endpoint rules, grid-search options and 96 training starts per volume. The upstream evaluator can jump further and return a selected position. Do not mix these scores with the matched controllers above.

| Upstream method | Exact at 25 | Exact at 50 |
|---|---:|---:|
| Fixed-step coordinate sweep | 14.36% | 37.43% |
| Hill climbing | 9.63% | 70.85% |
| Quadratic line search | 12.79% | 78.74% |

The [underlying outputs](standard/results.json) use a separate evaluation harness. The official training and raw-image environments also differ on exits and timeouts. See the [fixed transition tests](Accounting.md).

The bundled ONNX was trained on all 40 volumes. We excluded it from the comparative claim. The [training test](ppo_timing.json) used 4,096 steps of the fold-zero setup to check the pipeline. We checked all 12,400 blend records across five folds for held-out parent IDs. We subsequently [evaluated all 15 fold-specific checkpoints](PPO/README.md). PPO beat our single-axis controller at both caps. We did not retrain PPO.

## Run the controller on the offline twin

After installing the requirements below, set SEM_DATA and run the following command from the root. Omit --start to sample uniformly. Use --policy date for the seven-session refit, learned_axis for one control at a time, lmin_quad for the strongest classical reference or once for one correction then search.

    python -I -B native/tune.py --volume vol_01 --start 2 -2 2 --policy learned --cap 25

The program reads the saved weights for the appropriate held-out split. It sends a relative command to SEMFastGym, measures the returned image and chooses the next command in that episode. No precomputed path, network service, LLM or physical microscope is used. Identification of the region selects the appropriate held-out model in the evaluator. The policy sees no volume ID.

[Read the release audit](Audit.md) before interpreting the original decision flag. Rebuild the [transfer figure](Transfer.svg) with python native/figure.py.

## Verify the archived results

Run from the root with CPython 3.12. This check uses the standard library only.

    python -I -B native/verify_native.py

It recounts every episode and checks 177,422 trajectories for seven methods at cap 25. The full analysis checks path summaries for 1,064,532 runs. We compared [1,920 raw Gym trajectories](reports/raw_check.json) with archived paths using the first 16 hashed starts per volume for the main, unit search and one-axis policies. All 45,597 frame comparisons passed. This is a sample, not a full independent replay.

## Rerun from the original dataset

Use a fresh Python 3.12 environment. The following PowerShell commands start in the extracted repository root. Set SEM_DATA to the extracted folder containing volumes.csv. Choose an empty output folder. Do not set SEM_WORK for this route. Features will be recomputed from the micrographs and the official extension. The cached run used the same frame descriptors from the earlier margin study plus newly built upstream feature tables. Byte-for-byte identical optimization across BLAS or library versions is not assumed.

    python -m pip install -r native/requirements.txt
    $env:SEM_DATA = 'D:\data\sem_fastgym_v1'
    $env:NATIVE_WORK = Join-Path $PWD 'native-reproduction'
    $env:KG_UP = (Resolve-Path 'benchmark/screen/evidence/upstream').Path
    $env:PYTHONPATH = $env:KG_UP
    $env:WORKERS = '4'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    New-Item -ItemType Directory -Path $env:NATIVE_WORK
    python -B native/lock.py verify
    python -B native/test_policy.py
    python -B native/signals.py build
    python -B native/signals.py fit
    python -B native/run.py
    python -B native/analyze.py
    python -B native/check_raw.py
    python -B native/standard.py
    python -B native/spectrum.py build
    python -B native/spectrum.py evaluate

The score tables are in the new output folder under reports. Compare them with [summary.csv](reports/summary.csv). The optional preflight and original fold training examples require a clean external checkout at revision 95d5048c8623050ba747a8a16940952c23c87350. The packaged upstream snapshot is sufficient for the commands above. Preflight outputs containing checksums must be created in a fresh directory.

## Provenance

[SEM-FASTGym V1.0, Zhang et al.](https://doi.org/10.5281/zenodo.25042491) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Upstream source and license](../benchmark/screen/evidence/upstream/LICENSE). Recorded frames in the offline replay are selected unmodified images. Frame sequences, plots, training and scores are derived work. No live microscope was controlled. The preprint is excluded. No verified volume-to-specimen mapping was available. This work does not establish a hardware or unseen-specimen result.

