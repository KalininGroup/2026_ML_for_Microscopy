# From the pinned inputs to the two prediction tables

## Choose the check

| Goal | Entry point | Inputs and hardware |
| --- | --- | --- |
| Check published numbers and file integrity | `python3 verify.py` | Python standard library, offline |
| Recompute comparisons from saved individual decisions | `python replicate/verify_additional.py` | CPU environment, offline |
| Plot and fit one development example | `python inspect_one.py --out work/example` | Prepared development data, CPU |
| Rebuild the challenge CSVs | `python reproduce.py --task both --download --out work/review` | Linux, Python 3.12, CPU |
| Generate independent audit examples and fit both methods | [Instrument audit](audit/README.md) | Prepared data, CPU |
| Regenerate experimental uncertainty controls, solver sweeps and additional benchmarks | [Research workflow](#research-workflow) | Optional. The larger studies use CUDA and substantial scratch space. |

The first two checks operate on records shipped here. Running the fits takes longer. The published raw inputs remain with their custodians. No account, language model, API key or private service is needed to run the scientific code.

## CPU environment

Use a fresh checkout. Run all commands from its root unless a command explicitly changes directory. Do not use Python's `-O` flag. Several numerical checks use assertions.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
python replicate/verify_additional.py
~~~

Git is needed to install the [challenge kit](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d). The kit installs the public download client. For a graphical introduction, open [quickstart.ipynb](quickstart.ipynb) in a notebook environment using the same interpreter.

## Refit

~~~bash
python reproduce.py --task both --download --out work/review --workers 2
~~~

Use `--task scored` for the synthetic task or `--task real` for the four STM panels. Use `--workers 1` to reduce memory use. Each run takes a **new output directory**. Fitting the 300 simulated maps and the four measured ones takes tens of minutes on a desktop CPU, depending on load. The default cache is `work/data-1f0c22f`. A pre-downloaded unmodified dataset can replace `--download` with `--data /absolute/path`.

1. Select the required files at [revision 1f0c22f](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc). Verify every selected SHA-256 against [DATA.sha256](DATA.sha256). The December 15 replacement has 240 test identifiers and 1,200 files. Old test files fail verification.
2. Build a separate input view. The runner keeps published twist labels and free-text captions out of the measured-data view. It moves development answers outside the fitting directory, restoring them for evaluation after predictions.
3. Refit the spectra. Task 2 uses the frozen v1.1 functions in [FREEZE.json](FREEZE.json). Task 3 recomputes point estimates and block-resampling variation, then reads the uncertainty summaries in [results/real](results/real). The optional uncertainty step below rebuilds those summaries from spectra.
4. Compare the three generated tables with the archived ones. The program fails on differences. Use the first two files below for the challenge.

| In `work/review/` | Meaning |
| --- | --- |
| `predictions.csv` | 240 Task 2 estimates. The test answers remain private. |
| `real_predictions.csv` | Four Task 3 predictions and six reported fields per panel, in the original submission format. |
| `dev_predictions.csv` | 60 estimates with known answers. |
| `sensitivity_sorted_qmc.csv` | Alternative calculation of two uncertainty entries after fixing row order. Kept separate. |
| `verified.json` | Task 2 schema, identity and development checks. |

To use a GPU only for the four STM fits, install the optional CuPy dependencies and add `--devices 0` or `--devices 0,1,2,3`. CPU uses double precision. GPU rounding and nonlinear solver convergence can vary across hardware. Compare continuous estimates, winning templates, convergence flags and tolerance decisions if a byte-level comparison fails.

## Detailed checks and new simulations

The preparation-only command includes additional panels and calibration tables. The same pinned cache can be reused. Save the original path before changing directory.

~~~bash
python reproduce.py --task prepare --download --out work/source
export CASCADE_HUNTERS_DATA="$PWD/work/source/inputs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
python inspect_one.py --id pe_0896 --out work/example
python audit/reproduce.py --out work/audit --workers 2
python audit/reproduce.py --out work/confirmation --confirm --workers 2
~~~

The two audits each generate 1,032 new pseudo-experiments. The baseline and the proposed estimator see the same inputs. Their temporary `test` subdirectories contain these new simulations only. For the full set of Task 2 ablations and learned controls, run the following in a disposable copy. This script writes to `results/`.

~~~bash
python replicate/prepare.py work/task2
(cd work/task2 && bash run_all.sh)
~~~

## Research workflow

Most readers can stop after the CPU checks. The remaining experiments explore failure mechanisms and include negative results. Each shell script starts in a separate working copy prepared below. The scripts do not edit the reference checkout. Run stages **in order within a copy**. Some stages share caches and should run only once in that copy. Start a new working copy when changing a numerical configuration.

The profiling, field and solver studies used Linux, CUDA 12.9, a 12-thread Ryzen 5 7600 and four different GPUs. For models, the tested PyTorch wheel was 2.8.0+cu129. Install it first in a compatible CUDA environment if running the neural benchmarks. Check that the selected GPUs are visible to CuPy and PyTorch. Use a single visible training device on a 32 GB host to limit peak memory. The full sequence can take hours to days and tens of GB. The compact comparisons above require none of those raw intermediates.

~~~bash
# Optional neural-network dependency
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements-cuda.txt
python -c 'import cupy as c; print(c.cuda.runtime.getDeviceCount())'
git clone https://github.com/omniscale-ai/tbg-ipt.git work/tbg-ipt
git -C work/tbg-ipt checkout --detach ea4a28b4cfeaff84fa19352f3bb5585b1ad4229a
export SOLVER_ROOT="$PWD/work/tbg-ipt"
export DEVICES=0,1,2,3
export FIT_DEVICES=1
python replicate/prepare.py work/research
cd work/research
~~~

Adapt both device lists together. For example `DEVICES=0` and `FIT_DEVICES=0` select one GPU where the implementation supports it. The hardware benchmark and four-device parity tests refer to the original configuration. The shell scripts set single-threaded BLAS and offline input use. `SOLVER_ROOT` must point to the Git checkout, including its `src` directory. All following commands start in `work/research`.

### Reference curves, Task 1 and uncertainty

~~~bash
bash replicate/solver.sh reference
bash replicate/uncertainty.sh
~~~

The first stage runs two fresh 1.05° sweeps, with dielectric constants 5.5 and 6, recovers the cascade landmarks and compares peak definitions. The second runs the four panel geometries twice. Each includes the 86 template truths and 32 harder controls. The historical table follows the original CT-QMC order in those controls. The corrected sensitivity follows the sorted filling blocks. Both recalibrations use otherwise identical simulated nuisance values and draws. Outputs go to `work/uncertainty`. To run those fits without CUDA, set `UNCERTAINTY_CPU=1`. Recomputed sweeps can change near an instability when the reduction order changes.

### Physical library and held-out observables

~~~bash
for stage in cpu boundary midway compare thermal; do
    bash replicate/solver.sh "$stage" || exit 1
done
bash replicate/evidence.sh
for stage in surveys widths rank; do
    bash replicate/crossview.sh "$stage" || exit 1
done
bash replicate/chemical.sh forecast
python replicate/references.py --download
export FULL_SOURCE="$PWD/work/reference_labels"
bash replicate/chemical.sh compare
bash replicate/chemical.sh temperatures
~~~

The forecast stage writes sealed Choi and Zhang predictions before the optional reference download. To use local data instead, set `FULL_SOURCE` to the unmodified pinned dataset and call `python replicate/references.py --data "$FULL_SOURCE"` after forecasting. Keep this location separate from the reduced input view. The original targets are known today. Replaying a forecast cannot restore the original blinding.

### Paired experiments, mismatch and learned controls

~~~bash
for stage in exploration primary common continuous curved noise registration devices middle; do
    bash replicate/paired.sh "$stage" || exit 1
done
bash replicate/transfer.sh
bash replicate/ladder.sh
for stage in train dev test physics controls; do
    bash replicate/shifts.sh "$stage" || exit 1
done
bash replicate/family.sh
~~~

The paired scripts retain block profiles for reuse. The `--remove` option in the scoring code excludes the generating candidate from a comparison. The reference ladder has an explicit, fixed list of solver inputs, evaluated separately from the factorial grid. The uncertainty and paired scores refer to different tasks.

### Energy transfer and optical comparison

~~~bash
for stage in selftest spectral simulations devices report; do
    bash replicate/calibration.sh "$stage" || exit 1
done
bash replicate/chemical.sh correction
bash replicate/chemical.sh deployment
bash replicate/optics.sh landmarks
bash replicate/optics.sh shape
~~~

The deployment studies read the recorded Split coefficients from [deploy.json](results/transfer_model/deploy.json) and the original Choi comparison. This keeps the test of those specific coefficients separate from numerical changes in a new calibration.

### Intervention type and domain transfer

~~~bash
bash replicate/solver.sh shifted
for stage in train alternative-dev mixed-dev test alternative-test mixed-test; do
    bash replicate/specificity.sh "$stage" || exit 1
done
bash replicate/solver.sh quarter
bash replicate/specificity.sh risk
bash replicate/solver.sh interaction
bash replicate/solver.sh orbitals
bash replicate/shape.sh
bash replicate/specificity.sh domains
~~~

The 48 intermediate solutions first test the classifier and then serve as calibration data for a separate experiment on 96 further solutions. In the last study only the Hamiltonian approximation changes at matched material coordinates. The frozen detector is reused. Training from scratch may change exact float values and hashes. The compact score files, fixed protocols and explicit seeds make statistical checks independent of training repeatability.

### Symmetry and continuation

The [reflection test](reflection/REFLECTION.md) needs both of the 11.6 K CT-QMC tables. The numerical [continuation test](pathways/DIRECTION.md) uses the matched 11.6 K curves from the thermal stage. Each path is generated from the saved predecessor, including the final forward state at the start of the descent. A restart is a different experiment from a new sweep.

~~~bash
bash replicate/reflection.sh
for stage in reference restarts fresh catalogue orbitals; do
    bash replicate/directions.sh "$stage" || exit 1
done
~~~

The extra [low-temperature experiment](restricted_eval/THERMODYNAMIC.md) is optional. Its simulation stage can run on the public inputs. The measured comparison is limited to participants already authorised to use the two Yu et al. panels. They are outside the download inventory. Keep the original data and metadata outside the repository. Neither this step nor those panels are needed for either challenge prediction table.

~~~bash
bash replicate/thermo.sh solver
# Only for authorised users. The local root contains experiment/yu2022.
export YU_INPUTS=/absolute/path/to/authorised/local/root
bash replicate/thermo.sh forecast
bash replicate/thermo.sh compare
~~~

## Provenance and safeguards

- [NOTICE.md](NOTICE.md) gives the prior work, sources, AI contributions and changes. [METHODS.md](METHODS.md) defines the claims, diagnostics and study populations.
- The original time records describe the run that produced these results. The lab mount names in those records refer to isolated scratch directories. The scripts above use local paths. The calibration wrapper sets `TRANSFER_CACHE` under `work/` to override the historical default cache location in the registered code.
- Input data, original solver states and network checkpoints are obtained or generated locally. The release includes the derived scores, model hashes and code needed to inspect results.
- The raw source plots and reported twists use different instruments and conventions. Treat the real-panel values as diagnostics. Only the organisers can assign an official blind-test score.

## Reading the timestamps

Run `python replicate/register.py` in the clean checkout. For each SHA-256
entry in a UTC file, the program searches the distributed files by content.
Raw input arrays, model weights, discarded pilots, development drafts and
scratch files are excluded. The timestamps document the sequence of this
analysis. They were recorded on the local host and carry no independent
timestamp authority.

| Original working location | Where to check the record |
| --- | --- |
| `origin_stats/locked.json`, `mix_stats/locked.json` | `results/specificity/locked.json`, `results/simultaneous/locked.json` |
| `origin_stats/dev/`, `mix_stats/dev/`, `origin_maps/`, `origin_controls/frozen.json` | Identical file under `results/plans/receipts/` with the full original relative path. The smaller results JSON files elsewhere can use different whitespace. |
| `reference/deploy.json`, `holdout/blind/locked.json` | `results/transfer_model/deploy.json`, `results/choi/locked.json` |
| `risk_stats/locked.json`, `repeat_decisions/locked.json` | `results/risk/locked.json`, `results/repeat/locked.json` |

The [training protocol](specificity/protocol.utc) records the first version
of the network code at 19:09:14 UTC. [The replacement](specificity/resume.utc)
at 19:13:54 checks finiteness in smaller batches and reclaims unused memory.
The inputs, objective and random seeds are identical. Four completed networks
were retained. See the [incident record](specificity/RESOURCE.md) for what
could vary between devices and what was known when the change was made.

For the distortion study, read the [changes and digests](results/ladder/DEVIATIONS.md).
For the temperature analysis, consult the [full account](docs/TRANSFER.md),
[conditional results](results/transfer_model/confirm.json),
[tables](results/transfer_model/TABLES_TRANSFER.md) and
[historical inventory](results/transfer_model/MANIFEST_TRANSFER.json).
The inventory and original registration describe an earlier working directory.
They also record a draft, pilot scripts, caches and inputs that are omitted.
The runnable paths for the reduced checkout are the scripts in `replicate/`.
Commands in historical records describe the original directory layout.

## Additional acquisition checks

In the scratch copy, `bash replicate/transfer.sh` includes the nested-window
check with a second estimator and the four disjoint partitions. The second
estimator runs serially. After the off-grid, cube and quarter sweeps,
the following commands measure warning signs on the 144 material maps.
The final line also requires the trained networks and the risk experiment.

```bash
python study/margin_fit.py --cube cube --quarter quarter --out angle_warning --devices "$DEVICES"
python study/margin_stats.py angle_warning
python study/margin_stats.py angle_warning --verify
bash replicate/specificity.sh repeat
```

The two groups of 48 quarter-step materials serve as development data for
the repeat policy. Only the acquisition draws are new. No further fitting
uses the scores from the last command.

## Independent field postprocessing check

The field study uses the registered 0.2 maximum gap. A supplementary check
raises it to 0.201. During a fresh reconstruction the optional cache used
by `fields_resume.py` was found to omit that tolerance. The cache key now
includes it. The review also caught a missing input to the optional parity
calculation. The wrapper now passes the conditional comparison explicitly.
Fresh runs with and without caching agree. Three fallback counters went from
one to zero under the relaxed rule, in HF and LMF for the diagnostic oracle
and in HF2 for the 46.4 K diagnostic. All costs, conclusions and sealed rows
were unchanged. The field inventory is the historical one. Use the root
`CHECKSUMS.sha256` for current files and the [verification record](results/fields_shape/verify.json)
for the corrected replay.

## Additional tests of transfer

The following commands use the research copy and data paths above. Complete
the reference, CPU, boundary, thermal, shifted, quarter and orbital sweeps
first. Keep the original perturbation networks, the simultaneous-change
networks and the survey/zoom transfer files. The two main submission tables
do not depend on these tests.

### Confidence in angle calls

The margin tests require the extra CPU spectra and the four 11.6 K
boundary controls. The second command also needs the disjoint tiles
generated by `transfer.sh`. It includes the warning study described above,
so it can reuse the same directory.

~~~bash
bash replicate/margins.sh frozen
bash replicate/margins.sh windows
python study/trust.py angle_warning work/pairs/transfer/tiles --verify
~~~

### Two training fields and a third held-out field

Use the original `specificity.sh` ensembles and risk lock. For this
sequence use a fresh working copy for new checkpoints. The survey
selector sees training inputs only from the two-field classifier.
Model training is separate from tests on newly simulated maps.

~~~bash
bash replicate/rescue.sh grid
bash replicate/rescue.sh train
bash replicate/rescue.sh test
bash replicate/unseen.sh grid
bash replicate/unseen.sh train
bash replicate/unseen.sh test
bash replicate/unseen.sh route
~~~

### Estimating angles on four instrument geometries

The first pair uses the 1.05-degree CPU reference and both orbital
fields. The second pair includes the earlier two ensembles from
`shifts.sh`, the geometry-specific additional training and the HF2
test grid from `rescue.sh grid`.

~~~bash
bash replicate/bias.sh calibrate
bash replicate/bias.sh transfer
bash replicate/bias.sh train
bash replicate/bias.sh compare
~~~

### Numerical path sensitivity

After `directions.sh reference`, `restarts` and `catalogue`, run
the local jump and paired fine-frequency checks. If no state converges
on a path, its failure record counts toward the trajectory inventory.
It contributes no comparisons. The original multiprocess run stopped
on an empty descending path. We recorded every failed attempt, corrected
the empty-path handling, and reran one interrupted ascending trajectory
from its initial state under the same seed. No best path was selected.

~~~bash
bash replicate/rescue.sh local
bash replicate/directions.sh paired
~~~

### Chemical potential on two further devices

The extra boundary calculation at 6 K uses public theory inputs.
The second command requires separate permission for local access to
the two named Xiao/Zondiner panels, credited in [NOTICE.md](NOTICE.md).
These panels were excluded from the input manifest. The program checks
their hashes, reads only the filling and chemical potential, and emits
aggregate statistics. The file names contain the reference angles.

~~~bash
bash replicate/local_mu.sh models
export XIAO_INPUTS=/absolute/path/to/authorised/local/root
bash replicate/local_mu.sh compare
~~~

### Transferring a discrepancy correction

In a scratch tree, run the reference, CPU, boundary, thermal and interaction
stages of `replicate/solver.sh` first. The first step below collects local
predictions from the named stages. Nothing is downloaded by these steps.
The original frozen projection is preserved for audit only. All steps use
the corrected `portability/portfit.py`.

~~~bash
bash replicate/portability.sh prepare
bash replicate/portability.sh measure
bash replicate/portability.sh controls
bash replicate/portability.sh check
bash replicate/portability.sh compare
~~~

Compare the files in `work/projected` with the archived decisions under
`results/portability`. The control draws, solver comparisons, projected
fits and direct least-squares check are separate from the blind estimator.
The maximum absolute discrepancy should be small. Exact timing, software
hashes for resaved archives, and last-digit rounding depend on hardware.

### Extra transfer tests

Run the earlier change detector, `rescue.sh` and `unseen.sh` stages first.
For the path test complete `directions.sh catalogue` as well. The screening
test expects the inputs assembled by `portability.sh prepare` and all
three simulated fields from the unseen-model test.

~~~bash
bash replicate/unseen.sh paths
bash replicate/unseen.sh triad
bash replicate/portability.sh screening
~~~

The three-field experiment uses the existing mixed training roster. It
changes one third of the 2,880 blocks, locks eight newly trained networks
and scores them on fresh instrument draws. The screening test compares
three solvers on the 47 jointly eligible off-grid coordinates. Processing
the two largest voltage geometries in smaller batches avoids GPU memory
limits. The optional single-variant switch in the Python script permits
parallel processing of independent batches with the same seeds.

## Threshold limits and selection from the survey

These first two commands use the shipped per-observation simulation scores
and require only NumPy. The first recomputes the original risk and the
family resampling. The second uses integer counts for a separate check
of all empirical single-threshold maxima. The two data paths in the
freeze record have been mapped to their public locations, with hashes intact.

~~~bash
python safeguard/safeguard.py --paths results/path_effect --third results/third --out safeguard/results.json --verify
python replicate/rate_certificate.py results/path_effect results/third safeguard/results.json safeguard/rate_certificate.json --verify
~~~

After the triad experiment, use the same scratch tree for the four
survey classifiers and the known-field test. All six instrument draws use
one locked model set. The original run split alternate replicates across
two GPUs. The recipe runs them in sequence on one GPU.

~~~bash
bash replicate/unseen.sh specialists
~~~

## Selection under noise and training across numerical paths

For the three-field extension, run the following in a scratch tree
after `unseen.sh specialists`. No networks are trained in these three
steps. Binary selection keeps the survey probability of HF2 and
allocates the rest to a single three-field bank. Use this score
table for the two calibrated thresholds. The original measurements
for the test of excess noise are independent of these calibration
draws conditional on the same simulated materials.

~~~bash
bash replicate/unseen.sh binary
bash replicate/unseen.sh noisy
bash replicate/unseen.sh limit
~~~

The last step freezes the more conservative rule using only the preceding tables, then generates 24 new matched repetitions per noise level. The original run split repetition indices modulo four across four devices. Each repetition used the same device for both noise levels. [Schedule, receipts and checks](limit/README.md) distinguish this extra experiment from the initial six-repetition test. No fitting of the material or new training is needed for either noise study.

For the separate path experiment, first complete `unseen.sh paths`.
The two-score calibration [audit](duo/README.md) needs only its stored
data. The next command trains two new banks with strictly disjoint
angle sets for fitting and evaluation. Allow about 1 GB of extra
scratch space for this step. Both alternating halves of the training
set must be present before the completion hashes are written.

~~~bash
bash replicate/unseen.sh mixpath
~~~

The original training used two GPUs in parallel, one for each bank.
The single-device recipe runs them sequentially. Verify summary
statistics from the checked-in decisions with no training by running
`python replicate/verify_additional.py` from the repository root.
Timestamps and weights are run records. New fits on another GPU can
differ in floating-point rounding and the resulting optimization path.

## Numerical replication of the two-choice rule

~~~bash
python replicate/recheck_choice.py results/binary results/binary/repeated.npz results/binary/hardware.json --verify
~~~

This independent calculation enumerates positive-negative pairs with half
credit for a tie, reformulates the selector probabilities using differences
of logits and counts changes in decisions between GPUs. Replicates with
even and odd indices were initially scored on a 4060 and 3070, respectively.
The second pass used a 4060 Ti and a 2080 Ti. The network weights and
all acquisition draws were fixed.

For the comparison of ordinary and amplified noise, an initial check
found slightly different survey logits across GPU types despite identical
surveys. We therefore computed both conditions on each GPU. The two
stored results use one GPU per paired comparison, 4060 first and 3070
as a numerical repeat. The code checks exact equality of survey logits
within each comparison. The repeated calculations add no new samples.
