# Eutectic carbide segmentation and sequential SEM acquisition

Microscopy Hackathon 3 · Challenge 3.19 *Know when to stop: reliable SEM measurement* · single-participant team (online)

**Submission:** [project summary (PDF, 2 pages)](docs/summary.pdf) · [video, about 2 minutes](https://youtu.be/TxVYCTQweBU) · [summary source](docs/summary.md)

- Random forest (RF) fusion of high-dwell BSE and SE reached **5.76 pp** all-ROI area MAE, compared with **20.06 pp** for the starter's fitted threshold on low BSE and **14.26 pp** for the training-set mean. <!-- csv mae_all_pp/rf_high_pair mae_all_pp/starter_low mae_all_pp/training_mean -->
- The sequential RF at cap **0.75** reached the same **5.76 pp** at the reported precision, for about **67%** of the cost of always using fusion. <!-- csv upgrade_fraction_cap/rf_sequential/0.75 mae_all_pp/rf_sequential/0.75 cost_pct_of_fusion/rf_sequential/0.75 -->
- The acceptance signal failed on held-out specimens at that cap. **4** of the **5** accepted regions exceeded the **5 pp** error tolerance. <!-- csv n_wrong/rf_sequential/0.75 n_accepted/rf_sequential/0.75 tolerance_pp -->

We classify eutectic carbide on registered 1024 × 1024 central crops from scanning electron microscopy (SEM) and evaluate the estimated area fraction and acquisition decisions by holding out entire specimens. BSE and SE denote backscattered and secondary electron imaging, respectively. See the [frozen configuration](config_frozen.json), [result table](results/metric_summary.csv) and [figure sources](figures/SOURCES.md).

## Pre-hackathon work and attribution

- The participant used no work of their own from before the hackathon. We reused the MicHack3 challenge starter's data loading, Replay, fitted threshold, quality gate and cost-matched random control. The starter, *Know when to stop: reliable SEM measurement challenge starter*, is MIT-licensed and was pinned to commit `9521d94`. [Pinned starter](https://github.com/DL4EM/michack3-reliable-sem/tree/9521d94c5ecef9b7bf823643dae11a317b577593) · [MIT license](LICENSE)
- The data are HCCI SEM v1, Zenodo 21931379 (2026), by Björn-Ivo Bachmann, Marie Stiefel, Martin Müller and Frank Thomas Mücklich, with Darius Weidner as data curator. We used the starter's selected 48 images from 12 regions and the binary eutectic carbide references on their registered central crops. The data are licensed CC BY 4.0. [Dataset](https://doi.org/10.5281/zenodo.21931379) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- The RF uses multiscale feature types inspired by WEKA Trainable Segmentation.
- We used AI assistance for code and writing. The participant chose the challenge, froze the configuration and checked the results.

## Data and execution

Obtain the selected public data using the command in the pinned starter README. Its downloader checks the registered image sets and shared references, then applies the standard central crop during preprocessing. The default output is `data/processed` in the starter checkout. [Starter README](https://github.com/DL4EM/michack3-reliable-sem/blob/9521d94c5ecef9b7bf823643dae11a317b577593/README.md#public-data)

```sh
git clone https://github.com/DL4EM/michack3-reliable-sem.git
cd michack3-reliable-sem
git checkout --detach 9521d94c5ecef9b7bf823643dae11a317b577593
python -m pip install -r requirements.txt
python scripts/download_data.py
```

For an existing source archive, the starter README gives `python scripts/download_data.py --archive '/path/to/HCCI Dataset .zip'`. To repeat preprocessing from the downloaded raw files, run `python scripts/download_data.py --prepare-only` in the starter checkout. [Starter data guide](https://github.com/DL4EM/michack3-reliable-sem/blob/9521d94c5ecef9b7bf823643dae11a317b577593/data/README.md)

Set `DATA` to the resulting processed directory and run the following from this repository's root. The reported Python and library versions are in [run metadata](results/run_metadata.json).

```sh
python -m pip install -e '.[test]'
DATA=path/to/processed
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m rf_sem.evaluate --data "$DATA" --output ../results --jobs 4
```

The data-free tests and the numerical checks for this README and the summary draft can be run independently of the benchmark.

```sh
python -m pytest -q -m 'not real_data'
python tools/check_numbers.py
```

## Freeze and blind protocol

The configuration was frozen in `90be7e2` at **2026-12-15 18:34:35 UTC**. The implementation is `69f1aa4`, and the recorded results are in `fccfb8b`. A Git diff from the freeze to the packaged revision confirmed that `config_frozen.json` is unchanged. The evaluator also compares the working file byte for byte against the version in its creation commit.

```sh
git diff --exit-code 90be7e2 HEAD -- config_frozen.json
```

The reference-replacement test trains and runs the folds independently with the original references and with the held-out references replaced by random masks in memory. The second-stage real-data test found byte-identical blind decision CSVs and pixel-identical binary predictions across all three folds. The scoring references changed. To rerun the real-data test, use the processed dataset and the following command.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SEM_TEST_DATA="$DATA" python -m pytest -q -m real_data
```

## Experiment and outputs

- A single RF is shared across low BSE, high BSE and high SE. It uses per-image 1st and 99th percentile normalization, filters at four scales and features for view type. Training samples 4,096 pixels uniformly per image. Inference covers every pixel.
- Within each outer fold, inner validation alternates holding out each of the two training specimens. The low-view risk is the standard deviation of tree-wise area fractions. The post-upgrade risk is the maximum of that statistic for each high view and the area-fraction difference between the high views. At each stage the cutoff accepts as many inner-validation regions as possible with zero errors above the **5 pp** tolerance. <!-- csv tolerance_pp -->
- The sequential policy acquires low BSE in ROI ID order. It accepts the current estimate or, if a slot remains, acquires high BSE and high SE. It averages their pixel probabilities, thresholds the result and uses the updated risk to accept or hold. It resolves each ROI before moving to the next.
- The starter quality gate acquires low BSE everywhere first and assigns high BSE in priority order. RF random upgrades match the sequential policy's realized high-pair spend. Starter random upgrades match the starter gate's realized high-BSE spend. Both controls select upgrade targets across the held-out specimen. A high pair and a single high BSE have different costs at the same cap.
- The evaluator writes `blind_decisions.csv` before opening the outer references for scoring. The CSV records the policy, region, area fraction, mask hash, decision, acquisition order and cost. The `cost_proxy_prefix_roi_order` field accumulates spend in ROI order. The starter's batch acquisition has a different chronology. The scored output `roi_scores.csv` adds comparisons with the references.
- [Per-seed metrics](results/per_seed_metrics.csv) contain fold and seed results. The [metric summary](results/metric_summary.csv) aggregates all policies. Random controls report the median and range over seeds 0–19. Specimen means have equal weight. Conditional metrics are blank when no predictions were accepted. The training-set mean has no segmentation IoU.
- Replay cost sums the dwell time per pixel (µs) multiplied by the number of registered crop pixels for each acquisition. It uses metadata dwell times of 0.3 or 0.5 µs for low BSE and 10 µs for high views. Measured acquisition time and dose are outside the scope of this proxy. [Starter evaluation protocol](https://github.com/DL4EM/michack3-reliable-sem/blob/9521d94c5ecef9b7bf823643dae11a317b577593/docs/evaluation.md)
