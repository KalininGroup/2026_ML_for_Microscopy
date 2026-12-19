# Challenge 1.3: decision-making forensics

Reconstructing the preference function of an LLM agent that drove an atomic force
microscope, from its recorded decision traces alone. What we find: the agent is
predictable inside one run and a different agent in the next one.

## What is here

| path | contents |
|---|---|
| `src/common.py` | loads the traces and the AFM image, locates every candidate patch in the image, computes the 15 candidate features (12 after pruning) |
| `src/clogit.py` | conditional logit (McFadden 1974) with ridge penalty, bootstrap intervals, Wilson intervals, forward selection, baselines |
| `src/01_build_and_diagnose.py` | builds `results/features.npz`, checks the localisation, runs the menu-sharing and single-feature diagnostics |
| `src/02_planted_truth.py` | the control battery: planted utilities at three noise levels, coin-flip, permutation, zero-feature and misalignment nulls |
| `src/03_fit_real.py` | fits the preference function to the GPT traces and the organisers' simulated traces, four held-out splits, baselines |
| `src/04_consistency.py` | is the choice sequence consistent with any single utility: identical-menu agreement, the rationalisable fraction |
| `src/07_within_run.py` | within-run predictability: content, history and slot feature groups compared by cross-validated accuracy |
| `src/06_history_null.py` | the history-swap null: own history versus another run's history versus a random history |
| `src/05_figures.py` | the four figures |
| `results/*.json` | every number quoted in SUMMARY.md; `controls_v2_cvlambda.json` is the earlier control run whose criterion fired, kept as a record |
| `figures/*.png` | the four figures |

`bash run_all.sh` reproduces everything from the unpacked data on one CPU machine
(measured: see `results/run_all_stdout.txt` for the run we timed; `OMP_NUM_THREADS=3`,
no GPU, no network).

## Data provenance

Organisers' challenge data for problem 1.3 (Kalinin group, University of Tennessee
Knoxville; challenge author Kamyar Barakati), received from the organisers' Google
Drive as `data-20261218T013011Z-1-001.zip` (27 MB, 11 files) and unpacked into
`data/` (git-ignored, not redistributed here):

- `scan_main_0000.ibw`: one PFM/AFM scan, 256 x 256, six channels, read with `igor2`.
- `gpt_decision_trace_0..2.pkl`: three recorded GPT runs, 100 decisions each.
- `simulated_decision_trace_0..6.pkl`: seven simulated agents, 100 decisions each,
  objectives not disclosed.

No licence is stated for this data; it is used here only for the hackathon entry and
is not redistributed. The task description we worked from is the organisers' own
challenge text for 1.3.

**The pickle files were loaded exactly as supplied.** The project lead decided these
are the organisers' own files and may be unpickled. Every script that touches them is
run with `python -I` from a directory that holds only our own modules, and the
structure was inspected before anything was fitted.

## Environment

Python 3.12.4, numpy 1.26.4, scipy 1.15.3, matplotlib 3.10.8, igor2. CPU only,
`OMP_NUM_THREADS=3`. No cluster was used; no network access is needed after the data
is in place.

## How to run

```bash
unzip data-20261218T013011Z-1-001.zip -d data/     # gives data/data/*.pkl, *.ibw
OMP_NUM_THREADS=3 bash run_all.sh
```

## Credits and prior work

The method is standard, and the point of the entry is the evidence, not the machinery.

We name the work the method comes from, by author and year only: we did not open
these papers during the hackathon, so we give no volume or page numbers.

- Revealed preference, and the question whether a choice sequence is consistent with
  any utility at all: Samuelson (1938), Afriat (1967), Varian (1982); the largest
  rationalisable subset is Houtman and Maks (1985).
- Choice from a menu: McFadden's conditional logit (1974); Bradley and Terry (1952).
- Recovering a reward from behaviour: Ng and Russell (2000); maximum-entropy inverse
  reinforcement learning, Ziebart, Maas, Bagnell and Dey (2008).
- Calibrating an analysis on simulated data with known parameters: Cook, Gelman and
  Rubin (2006).
- The challenge, the data and the agent are the organisers'; the AFM/PFM scan is theirs.

We did not read the organisers' starter notebook, and no code from it was run.

## AI-use statement

The analysis code, the figures and the text in this folder were written by an AI
assistant (Claude) working under human direction, inside a time-boxed hackathon
session. Every number in SUMMARY.md and in the slides is produced by a script in
`src/` and stored in `results/`; none was typed by hand or taken from memory.
