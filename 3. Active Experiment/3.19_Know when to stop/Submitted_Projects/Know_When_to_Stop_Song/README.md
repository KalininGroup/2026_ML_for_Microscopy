# DAER-SEM | When can a microscope stop?

[Two-minute presentation](https://dylanhanks.github.io/SEM-Know-when-to-stop/video.html) · [Two-page summary](https://dylanhanks.github.io/SEM-Know-when-to-stop/report.pdf) · [Complete runnable project with data and results](https://dylanhanks.github.io/SEM-Know-when-to-stop/code.html)

For reproduction, download and extract the complete project ZIP above. The repository root provides the source for browsing.

Microscopy Hackathon 3, challenge 3.19. Frozen Directional submission materials. The project summary and captioned presentation are in docs/.

Our target is the eutectic-carbide area fraction of a registered 1024 × 1024 field. The operating question is whether to **release the original reading**, given a tolerance of five percentage points (pp). The primary test uses one BSE-low image. A second analysis of the same field challenges the result. A separately evaluated extension can request high-dwell BSE.

Start with DAER_SEM_report.pdf, figures/error_cost_coverage.png and the executed notebook. The two-minute English video is a separate, captioned silent MOV. A PDF and a video do not replace the code link required by the [submission instructions](https://kaliningroup.github.io/mic_hackathon_3/submissions/).

## Reproduce on CPU

1. Unzip the entire project. Open a terminal in the extracted folder containing this README. Use a clean Python 3.11 environment. Run the following commands in order.

```sh
python -m pip install -r requirements.txt
python primary.py
python -m jupyter lab DAER_SEM.ipynb
```

2. In Jupyter choose Run All Cells. The notebook copies the inputs to a new local folder named daer_run_… and writes results there. No download, account or GPU is needed once the dependencies are installed. The executed notebook is provided for immediate inspection. Source, CSVs and figures are also readable without Jupyter.
3. For a minimal replay, only primary.py is needed as the entry point. It fits on the two available training specimens and prints the held-out actions. The evaluation-only labels and high views are absent from the single-field function measure(). The field prediction is retained internally on abstention but reported_fraction is empty. No history is needed for this command.

For a full command-line replay, work in a fresh copy of the extracted folder as these commands regenerate local outputs. Use one CPU thread for BLAS to mirror the study. Execute in order.

```sh
python replay.py
python score.py
python checks.py
python mechanism.py
python figures.py
python report.py
```

The archived two-page account describes the frozen run and contains manually written interpretations and rounded values. Changing inputs requires a fresh scientific analysis. The portable scripts are in English. No historical viewer or prior model binary is needed. The original starter remains in official/ with its own README, MIT license, tests and data preparation code. Do not use its synthetic demo for this experiment.

## What was frozen

The study carries forward the team's own V4-0 area estimator. For each view model, the training labels are mean target occupancy in 2 × 2 blocks. Each ROI contributes 4,096 reproducibly sampled blocks to weighted logistic regression. Two intensity anchors are fitted on low-gradient pixels of each acquired image separately. The other features are relative gray offsets within 31 and 101 analysis-grid pixels. Training-only standardization and logistic weights are refitted per fold. All original low-view masks matched the stored V4-0 masks pixel for pixel. The candidate fraction is the hard-mask mean. This is a projected fraction, not bulk volume.

The test changes analysis scale without changing the physical field. Let M be the original 512-grid mask. Apply the same classifier on a further 2 × 2 block average, then repeat each coarse label to the original grid to get Z. Let G = 100 mean(Z and not M) and L = 100 mean(M and not Z). For any mask between the intersection and union, its area differs from M by at most max(G,L). This is an algebraic statement about a hypothetical set. There is no assumption that the true material identification lies inside this set. The actual reference area falls inside the stress interval on only four of seven accepted fields. This score is neither an error estimate nor a confidence interval.

- **Directional, primary** accepts the original value if max(G,L) ≤ 5 pp. Otherwise it abstains. The value 5 was taken from the official tolerance, before running the stress experiment.
- **Net, fixed control** uses |G − L|. Opposite changes cancel. This simpler rule did better on the observed report count. We did not promote it after viewing outcomes.
- **Donors** uses the range of the predicted area from the pooled fit and two single-specimen fits. **Joint** requires both donor and directional tests to pass.
- **Licensed** can acquire one BSE-high view on a directional rejection. In each outer training pair, validation runs in both directions. Pool the transitions from low rejection to high acceptance. Enable a retry when at least one new report is correct, none is wrong, and no in-tolerance candidate is destroyed. Only an accepted high result replaces the original. Otherwise withhold the report and retain the original as the internal candidate. Retry waives the license and tries every rejection. HighAll pays both costs and always uses high.
- **OldCallsLR** applies the previous decisions to the original LR measurements for offline attribution. DetailControl is a historical proxy. Neither is an independently discovered policy. Budget controls buy the k highest-stress fields per specimen or a random cost-matched set using the same adoption rule. They are batch experiments. Cost is the starter's proxy, summed dwell in microseconds times registered crop pixels, with no overhead or dose interpretation.

## Evidence and failure criteria

Read protocol.json for the original endpoint and failure conditions. The time record and hashes are local provenance, not an external preregistration. The primary endpoint passed against the complete v4.5 pipeline. The three mechanistic advantages and the stronger test against metadata at matched coverage failed. See results/tests.json. We did not tune any thresholds on outer outcomes. Mechanism.py is a clearly separated post-score diagnostic. No result from that file is read by replay.py.

| Policy | Correct / wrong / withheld | All MAE | Accepted MAE | Views | Total cost in millions |
|---|---|---|---|---|---|
| V1 M4 primary | 0 / 3 / 9 | 16.420 | 22.216 | 14 | 15.833 |
| V2 A6 | 0 / 0 / 12 | 12.374 | undefined | 20 | 8.389 |
| V3-5 | 0 / 0 / 12 | 4.966 | undefined | 24 | 10.066 |
| V4-5 | 4 / 2 / 6 | 5.138 | 3.184 | 14 | 26.005 |
| V4.5 | 4 / 2 / 6 | 5.211 | 3.184 | 12 | 5.033 |
| V4-0, always report | 8 / 4 / 0 | 5.329 | 5.329 | 12 | 5.033 |
| OldCallsLR | 6 / 0 / 6 | 5.329 | 1.261 | 12 | 5.033 |
| Directional | 7 / 0 / 5 | 5.329 | 1.526 | 12 | 5.033 |
| Net | 8 / 0 / 4 | 5.329 | 1.514 | 12 | 5.033 |
| Licensed | 7 / 0 / 5 | 5.329 | 1.526 | 15 | 36.490 |
| Retry | 7 / 0 / 5 | 5.329 | 1.526 | 17 | 57.462 |

All MAE includes withheld candidates. Accepted MAE is the mean of nonempty specimen means. The pooled Directional MAE on its seven reported fields is 1.657 pp. Compared with v4.5 the new candidates have higher all-field MAE and spatial error (9.331% versus 8.814%) and lower IoU (0.730 versus 0.754). Compared with V4-0 every primary candidate is unchanged. The improvement applies to reporting. Primary wrong stops were 0/12 overall and 0/7 conditional. The accepted fields were three as-cast and two each from the water- and air-cooled specimens. All six Detail fields passed and one of six Overviews was reported.

The net control improved macro accepted MAE yet worsened pooled accepted MAE (1.738 vs 1.657). It added a fourth as-cast field. With an equal quota of two per specimen, the old calls using LR values and the directional rank both scored six correct. The extra directional report was AsCast Overview Nital. The held-out Overview rank orders eight successful–failed pairs correctly, but all successful Overviews were as-cast. These comparisons mix specimen and failure status. They provide no independent evidence that the gate can distinguish a success from a failure within an unseen specimen's Overview pair.

The single-donor challenge produced 4 wrong directional acceptances in 12 and 5 wrong net acceptances in 13. Both enabled outer folds depended on the very same water-cooled Detail Vilella field as the sole positive training transition. Its initial area was already within tolerance in both fits. All three paid requests were on Overviews, so this evidence failed to transfer across observation scales. The three actual purchases gained no report. Cost per incremental correct report is undefined. Neither retrying every rejection nor a ranked allocation improved reporting for the five rejected cases. Forced switching damaged AsCast Overview Vilella (2.305 to 5.115 pp). Official fitted-threshold predictions, in contrast, benefited on AsCast Overview Nital (14.955 to 3.860 pp) and air-cooled Overview Nital (9.126 to 1.096 pp). The reporting value depends on the estimator and adoption rule. No claim is made about every possible extra view, including SE.

## How to read the files

- results/primary_unscored.csv contains the minimal low-only demonstration. results/trajectories.json records ordered actual requests, pre- and post-request scores, donor IDs, costs, actions and retained values for 1,356 paths including controls. These are repeated policy runs on 12 fields.
- results/roi_results.csv, summary.json, comparison.csv, specimen.csv and scale.csv include the official policies. Scoring uses the starter macro convention with empty accepted subsets omitted. Conditional rates and pooled rates are separate. Empty entries mean undefined or inapplicable. Archived official fractions and exact IoU recover integer aggregate TP as round(N × IoU × (pred + ref)/(1+IoU)). The training mean has no mask.
- results/stress.csv contains per-view diagnostics. The low and high predictions were made through separately charged replay requests. results/increments.csv separates tolerance crossings (Rescue, Damage) from the change in correct reports. Stress common errors use original and coarse masks. Donor common errors use the pooled and two donor masks. Their definitions differ from the archived 16-way intersection.
- results/training.csv, licenses.json and inner_checks.csv record both reciprocal training directions per fold. results/budgets.csv uses seed −1 for deterministic allocation and 0–19 for random controls. results/risk_coverage.csv evaluates fixed quotas per specimen. results/ranking.csv leaves single-class AUC missing. The official seed-17 random arm differs from our own budget controls. Its 20-seed distribution is in history/official/budgets_seeds.csv.
- figures/ contains the 12 reference/error panels and plots. results/*.npz contains masks. mechanism.md documents a post-score two-factor check. An artificial rebin changes normalization and effective filter support together. No inference about a calibrated physical resolution is warranted.
- history/ preserves the subset needed for offline comparisons, previous summaries and trajectories, the V4 masks and official baselines. The artifact inventory is a provenance index of the earlier working tree, not a list of dependencies. No archived test result enters a new decision. Results use the original held-out grouping. Historical outcomes informed our question, so this is iterative exploratory research.
- logs/ contains run and validation records. The notebook was executed cell by cell using IPython. Four scoring safeguards include frozen-input hashes, access-order checks, cost checks and cross-checks against the starter aggregator. These are program checks, not proof against malicious code.

## Data, attribution and intellectual provenance

1. B.-I. Bachmann, M. Stiefel, M. Müller and F. T. Mücklich (2026). *A Systematically Designed Open-Access SEM Dataset and Robustness Benchmark for Machine Learning-Based Microstructure Segmentation: A High-Chromium Cast Iron Case Study*, HCCI v1. [Zenodo 21931379](https://doi.org/10.5281/zenodo.21931379). © original creators, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We redistribute the starter-selected 48 registered central grayscale crops, 12 binary masks derived from magenta EutecticCarbides_all, and derived overlays. Approximate annotations, no endorsement implied.
2. T. Lindeberg (1994). [Scale-space theory: A basic tool for analysing structures at different scales](https://www.csc.kth.se/~tony/abstracts/Lin94-SI-abstract.html). Background on scale dependence. The block-averaging stress test is our implementation, not a reproduction of a continuous scale-space construction.
3. Y. Geifman and R. El-Yaniv (2017). [Selective Classification for Deep Neural Networks](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html). Background on abstention and risk versus coverage. We do not use their network or invoke their guarantees.
4. G. C. Cawley and N. L. C. Talbot (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://jmlr.csail.mit.edu/papers/v11/cawley10a.html). Motivation for freezing comparisons and keeping counterexamples.
5. [DL4EM challenge starter](https://github.com/DL4EM/michack3-reliable-sem/tree/9521d94c5ecef9b7bf823643dae11a317b577593). Reused data preparation, Replay, cost, controls and evaluator. MIT license retained in official/LICENSE.

The prior DAER project supplied the intensity estimator. The rules for testing directional versus net changes, licensing acquisitions on actual reporting transitions and the matched-estimator counterfactual were developed for this exercise. No other contestant's implementation, weights, predictions or individual results were used. The project used AI assistance for scientific ideation, programming, testing and writing. No first-in-literature claim is made. Team authorship and any public release remain subject to human review.
