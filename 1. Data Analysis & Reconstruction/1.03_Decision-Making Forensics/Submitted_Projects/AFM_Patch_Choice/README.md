# What Makes GPT Pick an AFM Patch?

Microscopy Hackathon 3, challenge 1.3: **Decision-Making Forensics**.

This code ranks each set of 20 AFM amplitude patches with a compact visual score. There is a separate linear score for each of the three real GPT traces. The supplied weights were estimated from rounds 1–30. The chronological test uses rounds 31–100, with no fitting to those 70 labels.

## Reproduce the results

1. Open the [challenge repository](https://github.com/KalininGroup/2026_ML_for_Microscopy) or the [challenge data folder](https://drive.google.com/drive/folders/16W7cHBUQkrmhtqxD47n8h-u4enUifmn6). From the original Challenge 1.3 starter package, put these four files in one folder (e.g. `data/`):
   - `scan_main_0000.ibw`
   - `gpt_decision_trace_0.pkl`
   - `gpt_decision_trace_1.pkl`
   - `gpt_decision_trace_2.pkl`
2. Set up a Python 3.10+ environment and run:

```sh
python -m pip install -r requirements.txt
python reproduce.py --data-dir data --output-dir results
```

The run checks the exact original file hashes, fits three fixed models, and repeats the fit after removing overlapping training crops for each test round. The results are checked against the table below. Use `--skip-purge` to run only the fixed model. No GPU, API key or internet connection is used after the original data and requirements are available.

| Split | Trace | Top 1 | Top 3 |
|---|---:|---:|---:|
| Fixed first 30 | 0 | 26/70 | 46/70 |
| Fixed first 30 | 1 | 22/70 | 39/70 |
| Fixed first 30 | 2 | 32/70 | 59/70 |
| Fixed first 30 | All | 80/210 | 144/210 |
| Overlap removed | 0 | 26/70 | 45/70 |
| Overlap removed | 1 | 22/70 | 38/70 |
| Overlap removed | 2 | 30/70 | 57/70 |
| Overlap removed | All | 78/210 | 140/210 |

**Top 1:** the first-ranked candidate matches GPT's recorded choice. **Top 3:** the recorded choice is in the three highest-ranked candidates. Chance with 20 candidates is 5% and 15%.

## Run the fitted scorer by itself

```sh
python predict_compact.py --trace 2 --patches candidate_batch.npy
```

The array must have shape `(20,20,20)` for one round or `(N,20,20,20)` for several rounds. Axes after the optional round axis are candidate, height and width. Preserve the original normalization across the scan to [0,1], rather than stretching each patch separately. This produces JSON lines containing the top three candidate IDs, raw scores and choice probabilities. Candidate IDs start at 0. Round numbers in the evaluation CSV start at 1.

## What's inside

- `predict_compact.py`: features, fitting and the standalone scorer.
- `compact_weights.json`: the fixed first-30 models.
- `reproduce.py`: full backtest including checksums, exact registration, overlap filtering and metric checks.
- `expected_metrics.csv`: reference numbers for the test.
- `requirements.txt`: NumPy and SciPy.

The backtest writes `metrics.csv`, `compact_weights.json` and `candidate_scores.csv`. The candidate table holds protocol, trace, round, candidate ID, GPT selection flag, model score, rank, model probability and the number of training rounds retained. Probabilities come from the fitted model, not the original GPT outputs.

## How the scores are built

Trace 0 uses five features for dark valleys, connected dark bands, Y-shaped and coarse junctions, and strong regular fine texture. Trace 1 uses six features for center flatness and corners, local gradients and entropy, relative brightness, and junctions. Trace 2 uses three features for relative left-to-right intensity changes, local stripe coherence, and coarse corners. The code applies within-round ranks for trace 0, within-round z-scores for trace 1, and training-set standardization for trace 2. It fits an L2-regularized conditional logit to the known choice among 20 candidates in each training round.

The overlap check registers the patches back to the original scan. It removes a training candidate if its 20-by-20-pixel window shares any pixel with a test candidate from that round. A training round is excluded from that fit if it loses its known winner or has fewer than two candidates. The scorer never uses coordinates as a feature; they are only used for filtering. Both tests stay on the same source scan.

## Credits and prior work

The original logs and scan are from the Challenge 1.3 data released by the Microscopy Hackathon 3 organizers; they are not bundled here. The discrete-choice setup follows Barakati et al., [*Inferring Experimental Objectives in Microscopy Experiments from Decision Traces*](https://arxiv.org/abs/2611.29814v2) (2026). The image features and chronological evaluation in this entry were selected for the challenge. After release and before the opening session, I inspected the supplied data, made a first viewer and ran preliminary feature comparisons. The score functions and tests reported here were developed for the challenge. AI assistance was used for coding, testing and drafting.