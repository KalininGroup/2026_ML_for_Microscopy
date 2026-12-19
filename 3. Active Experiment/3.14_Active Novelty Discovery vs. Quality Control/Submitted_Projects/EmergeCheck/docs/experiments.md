# Experiments and reproduction

Run the commands from the project root in the Python 3.12 environment described in the [README](../README.md#reproduce). New runs go in `results/reproduced/`. The notebooks use the archived results listed below. Run one study at a time and adjust `--workers` to the available memory. Use `--workers 1` if parallel execution runs out of memory.

## Original and revised simulator benchmarks

The original benchmark is in `results/full/`. The main revision compares nine policies across 2,700 episodes with paired seeds and 200 calls per episode. It records each step from reaching a region to nominating it. The revision also tests two held-out drift families, a switching-center reference, and a penalty near previously nominated regions. The evaluator joins reference regions and fault labels after the agent makes its decisions. [Original benchmark](../results/full/results.md) · [Main revision](../results/full-revision/results.md)

```text
python -m micnovelty benchmark --profile full --workers 4 --output results/reproduced/original
python -m micnovelty benchmark --profile full --revision --workers 4 --output results/reproduced/full-revision
```

The per-preset intervals in `paired_differences.csv` describe variation between seeds on the same map. Each seed produces new trajectories and injected faults within the recorded maps. The replay readings featured in the video are listed in `demo_cases.csv`. [Policy selection](../results/full-revision/selection.json) · [Video examples](../results/full-revision/demo_cases.csv)

## Reading the results

| File in `results/full/` and `results/full-revision/` | Contents |
| --- | --- |
| `manifest.json` | Configuration, seeds, versions, preset hashes, thresholds, and model selection by fold |
| `calls.csv.gz` and `episodes.csv` | Each acquisition and episode with its budget, decision, and labels joined after execution |
| `paired_differences.csv` | Policy differences for matching presets, scenarios, and seeds |
| `matched_readings.csv.gz` and `quality_metrics.csv` | Counterfactual readings at matching positions and metrics by artifact family |
| `results.md` and PNG files | Tables and figures generated from the logs |

Known artifact labels come from injected perturbations. The recorded curves can contain pre-existing measurement artifacts. The repeat experiment simulates background variation and persistent faults because the original replay returns the same curve for a given pixel. Each call costs one unit, including repeats. Timing for actual instrument acquisition, movement, and recovery lies outside this experiment.

Discovery AUC averages the cumulative fraction of reference regions found after each call, including warm-up. A region counts when the agent nominates one of its pixels using a reading without an injected fault. The reference map uses normalized integrated opening, persistence across cycles, and spatial connectivity. The agent scores pointwise descriptors of shape and quality. The main mode receives topography and acquired spectra. The `image2` ablation additionally exposes the mean spectral response per pixel, so results from that ablation reflect access to that extra information.

Keep held-out episodes for evaluation of the selected hyperparameters. The paired intervals reflect seed-to-seed variability in trajectories and fault exposure within each preset.

## Exploratory opening-targeted objective

After generic rarity yielded no discoveries in two presets, we tested a score aligned with hysteresis opening. It averages the opening at three predefined voltages on each acquired curve. Scores are calibrated on the development presets. The evaluator uses integrated opening and the full map. This analysis is exploratory because it was motivated by observations on the same maps.

```text
python -m micnovelty benchmark --profile full --objective opening --workers 4 --output results/reproduced/opening
```

The archived runs are in `results/full-opening/` for the opening-targeted objective and `results/full/` for the original hypothesis. [Opening-targeted report](../results/full-opening/results.md)

## Superpixel acquisition study

```text
python -m micnovelty superpixels --profile quick --output results/reproduced/quick-superpixels
python -m micnovelty superpixels --profile full --workers 4 --output results/reproduced/full-superpixels
python -m micnovelty superpixels --profile coverage --workers 4 --output results/reproduced/coverage-superpixels
python -m micnovelty superpixels --profile checks --workers 4 --output results/reproduced/checks-superpixels
```

SLICO uses topography alone before the first reading. The GP selects the best candidate pixel within each group, and the ranking penalizes groups that have consumed more calls. Periodic maximin coverage remains active. The study compares eleven policies, including GP without groups, maximin, regular blocks, SLICO at three scales, random pixel selection within the chosen group, and individual and combined checks.

A rare reading of acceptable quality can trigger a measurement at another pixel in the same group. A rare reading can also trigger a repeat at the same pixel, including readings provisionally classified as inconclusive. Each action costs a call and is linked to its originating reading. Corroboration uses the RMS curve difference divided by robust amplitude. The thresholds are 0.15 for repeats and 0.25 for neighbors. The sensitivity analysis applies alternative thresholds to the recorded trajectories after acquisition.

The tables are in `results/full-superpixels/`. `segment_diagnostics.csv` reports spectral heterogeneity within and across groups. `followups.csv` records each kind of check. `confirmation_sensitivity.csv` varies the thresholds, and `paired_differences.csv` shows effects by preset and scenario. The external PZT dataset has no documented co-registered topography for this comparison. The replay measures simulated repeatability and spatial consistency within the recordings. [SLICO](https://www.epfl.ch/labs/ivrl/research/slic-superpixels/) · [GP-UCB](https://arxiv.org/abs/0912.3995)

The exploratory `coverage` profile uses new seeds on the same maps to compare a weaker coverage penalty with group-aware selection confined to coverage calls. The `checks` profile uses a third seed set under mixed faults and held-out drift. It combines coverage-guided acquisition with neighbor and repeat checks, individually and together. [Coverage study](../results/coverage-superpixels/results.md) · [Follow-up checks](../results/checks-superpixels/results.md)

## Refining superpixels with acquired spectra

```text
python -m micnovelty adaptive --profile quick --output results/reproduced/quick-adaptive
python -m micnovelty adaptive --profile full --workers 4 --output results/reproduced/full-adaptive
python -m micnovelty adaptive --profile recheck --workers 4 --output results/reproduced/recheck-adaptive
```

The study uses the same PTO recordings and QC baselines. **SLICO with the GP posterior** adds predicted rarity from accepted curves to the topography. That channel has less influence where the GP is uncertain. **Local watershed** subdivides a group when two accepted curves differ and a third accepted curve corroborates one of them. The third reading can come from regular exploration or an active probe near the proposed boundary. The policy reuses the acquisition history when groups change.

In each fold, two presets determine the variant and the third is held out from tuning and model fitting. The full protocol is recorded before the test episodes. The recheck uses the locked decisions on new seeds with **100 calls** and smooth drift. The English protocol labels have their own file checksum. Protocol parameters and selections can be audited in the two manifests, alongside episode tables, paired differences, and per-preset results. [Full protocol](../results/full-adaptive/locked_protocol.json) · [Recheck protocol](../results/recheck-adaptive/locked_protocol.json) · [Watershed with markers](https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.watershed)

Under mixed faults, adaptive refinement had lower mean AUC than GP + QC at both budgets and accepted more artifacts per episode. SLICO with height, gradient, and roughness had the highest mean AUC and final discovery with a small increase in accepted artifacts in this scenario. Results vary by fault type. The main notebook shows the comparisons and uses GP + QC as the default. [200-call test](../results/full-adaptive/results.md) · [100-call recheck](../results/recheck-adaptive/results.md)

## GP kernel selection

```text
python -m micnovelty kernels --profile quick --output results/reproduced/quick-kernels
python -m micnovelty kernels --profile full --workers 8 --output results/reproduced/full-kernels
python -m micnovelty kernels --profile recheck --workers 8 --output results/reproduced/recheck-kernels
python -m notebook gp_kernel_comparison.ipynb
```

The study tested 22 configurations in GP + QC and in SLICO with height, gradient, and roughness + GP + QC. The leading development candidates were short-scale RBF for GP + QC and long-scale RBF for SLICO. Their tests used 200 calls, followed by a 100-call recheck with different seeds. The recommended setup is **GP + QC with the original Matérn 5/2 scale**. Matérn 5/2 was also retained for SLICO. The notebook documents the promotion criteria and how to load the kernel from `recommendation.json`. [Executed notebook](../gp_kernel_comparison.ipynb) · [Test](../results/full-kernels/results.md) · [Recheck](../results/recheck-kernels/results.md)

## Coverage cost

The extended replay runs GP + QC until it has discovered all regions or the evaluator can retrospectively certify saturation. The report uses `mean_curve.csv` and `manifest.json` to redraw the figure. [Coverage report](../results/coverage-cost/results.md)

```text
python -m micnovelty coverage-cost --workers 4 --output results/reproduced/coverage-cost
```

To regenerate the figure and report from saved data, copy `results/coverage-cost/` to `results/reproduced/coverage-report/` and run `python -m micnovelty coverage-cost --report-only --output results/reproduced/coverage-report`.

## Controlled improvement tests

This study evaluates quality descriptors, novelty based on the switching center, and alternative acquisition policies.

```text
python -m micnovelty improvement-tests --profile quick --workers 4 --output results/reproduced/improvement-quick
python -m micnovelty improvement-tests --workers 8 --output results/reproduced/improvement-full
```

The study verifies the recordings, masks, and decisions of the published baseline. Selection uses archived benchmark seeds. Confirmation uses another 20 seeds on the same recordings with the candidate fixed in advance. The published evidence supports keeping the submission policy. Use an empty output directory when repeating the study. The optional PZT evaluation runs when the official file is cached or supplied through `--pzt`. It uses PTO for calibration. Recorded processing times measure agent computation during replay. [Published results](../results/improvement-tests/results.md)

## Refinement study

```text
python -m micnovelty refinement --profile quick --workers 4 --output results/reproduced/refinement-quick
python -m micnovelty refinement --workers 8 --output results/reproduced/refinement
```

Two observations in the archived logs motivated this test. On the 1.7 µm map the published gate left about a third of the calls inconclusive. Under mixed faults it also spent more calls on injected faults than the ungated control, because a rejected reading leaves the GP's exploration bonus in place around a persistent fault. The study adds two switches that are off by default. `amplitude_free` removes `log_span`, the only quality descriptor that carries absolute signal scale. `spend_rejected` enters a rejected reading into the GP at the prior mean, which uses up the exploration bonus at that site.

The protocol is written before any episode runs. It records that the candidates were first tried in memory on the benchmark seeds and on scratch seeds 27001–27020. Confirmation uses seeds 52001–52020 on the same recordings, five scenarios, and five arms that share each seed. The two unchanged arms must reproduce the archived mixed-fault episodes exactly before the new seeds run. The promotion margins are those of the controlled improvement tests.

No candidate met every margin. Amplitude-free QC raised retention of fault-free readings on the 1.7 µm panel from 54.7% to 83.2% and mean discovery AUC in all five scenarios, by 0.010 to 0.027. The paired interval excluded zero under replay. It accepted 0.42 more injected readings per episode under mixed faults, above the 0.25 margin. Spending rejections cut calls on injected faults from 26.1 to 14.1 per episode under mixed faults and lowered AUC by 0.039 under transient faults. The same seeds also give a second estimate of the gate's discovery cost under mixed faults: 6.2 points fewer regions than the ungated control, with a paired 95% interval from 0.6 to 11.6. [Refinement results](../results/refinement/results.md) · [Protocol](../results/refinement/protocol.json) · [Verdict](../results/refinement/verdict.json)

## Alert-cost study

```text
python -m micnovelty alert-cost --output results/reproduced/alert-cost
```

Discovery metrics never fall when the agent nominates more readings, so they cannot reward the novelty score. This study re-scores 2,700 archived episodes without new acquisition. It sweeps the nomination threshold, ranks the K rarest accepted readings against K random ones, and charges a cost per nomination. Only arms whose path does not depend on the nomination are included, and each one reproduces its archived episodes at the published threshold.

Under mixed faults, nominating every accepted reading finds 39.8% of the regions and the published threshold finds 39.3%. The ranking does carry information: 33.7% of the five rarest readings fall in a reference region without an injected fault, against 8.8% of random accepted readings. A fixed threshold does not keep its meaning across maps. The analysis is post hoc, and rarity and the reference regions both derive from loop opening. [Alert-cost results](../results/alert-cost/results.md) · [Protocol](../results/alert-cost/protocol.json)

## Unseen-fault study

```text
python -m micnovelty unseen-faults --profile quick --workers 4 --output results/reproduced/unseen-faults-quick
python -m micnovelty unseen-faults --workers 8 --output results/reproduced/unseen-faults
```

The quality gate is trained and tested on faults from the same generator. This study refits it without one fault family at a time and measures what it then accepts, offline and in closed loop on seeds 61001–61020. It also adds faults that arrive in bursts of successive calls.

Pooled over the maps, acceptance rises from 24.0% to 90.9% for spikes, from 10.9% to 55.7% for low signal-to-noise and from 0.0% to 81.9% for clipping when the family is left out of training. Contact loss stays at 0%. In closed loop the gate blind to clipping accepts 16.5 injected readings per episode, against none for the published gate. No loss of discovery was detected. The reported reduction in accepted artifacts therefore applies to fault types represented in training. The burst comparison is inconclusive. [Unseen-fault results](../results/unseen-faults/results.md) · [Protocol](../results/unseen-faults/protocol.json)

## References

- [MExpSimu and its recorded datasets](https://pypi.org/project/mexpsimu/).
- [Chowdhury et al. · Quality-controlled active learning via Gaussian processes](https://doi.org/10.1038/s41524-026-02248-x).
- [Ziatdinov et al. · Bayesian active learning for scanning probe microscopy](https://doi.org/10.1021/acsnano.2c05303).
- [Binois et al. · Replication or exploration?](https://arxiv.org/abs/1710.03206).
