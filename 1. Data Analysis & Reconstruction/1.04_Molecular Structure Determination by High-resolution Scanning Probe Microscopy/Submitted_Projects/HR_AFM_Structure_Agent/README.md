# HR-AFM structure agent: Mic-Hackathon 3, Challenge 1.4

**Goal:** determine molecular structures (atoms and connectivity, including slightly out-of-plane side groups)
from HR-AFM frequency-shift images, with a stated confidence that can be checked.
TU Wien team: Swathi Dutt, Muhammed Musthaq. Challenge owners: Percy Zahl (BNL), Eric Altman (Yale).

## Method: Claude proposes → RDKit expands → ppafm decides

```
expert crop (Zahl's LoG-filtered PNG, pixel size from afm-scores.json) [+ tunnelling-current map]
  1. Claude (Sonnet 5.5, vision + tools) proposes 1-3 carbon cores    src/hrafm/agent.py
     and the number and kind of edge protrusions; a size hint
     (image extent in Å) is part of the prompt
  2. RDKit expands them into a candidate pool                         src/hrafm/generate.py
     (side-group variants + library structures); chemistry check,
     planarity filter, one fragment only, size cut (>40 % off)
  3. ppafm simulates the 8 best candidates at 3 tip heights            src/hrafm/simulate.py, rank.py
     (6.9 / 7.2 / 7.6 Å); each is compared with the experiment at
     the same Å scale (rotation/mirror search, normalised
     cross-correlation, same LoG filter as the expert crop)
  4. Softmax over the scores gives p; Claude may refine once more,
     then gives a final JSON with evidence labels or abstains
```
Every Claude call goes through `src/hrafm/cost_guard.py` (token count first, worst case reserved in a
ledger, per-molecule cap $0.10, daily cap $10).

## Install
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # includes ppafm and rdkit
cp .env.example .env                       # ANTHROPIC_API_KEY=...; never commit .env
cp config/pricing.example.json config/pricing.json   # fill in rates; missing rates stop paid runs
pytest -q
```
**macOS:** the ppafm wheel compiles its C++ part on first use with `-fopenmp`, which Apple clang rejects
(`Could not find compiled extension module ... GridUtils_lib.so`). Fix: `brew install libomp`, then in
`$(python -c "import ppafm,os;print(os.path.dirname(ppafm.__file__))")/cpp/Makefile` replace `-fopenmp` by
`-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -lomp` (in
CPPFLAGS and LDFLAGS) and run `make all` in that folder.
Data (not in git): link Zahl's share to `data/raw/HRAFM-exp-images` (see `data/README.md`).

## Run
```bash
# dry run first: counts tokens, shows worst-case cost, no paid call
python scripts/run_eval.py --predictor agent --generator --input png --split dev --kinds exact \
  --per-folder 2 --quality data/raw/HRAFM-exp-images/afm-scores.json --name mydev --dry-run
# paid run (resumes: finished cases are not paid twice)
python scripts/run_eval.py --predictor agent --generator --input png --split test --kinds exact,expert \
  --cases results/eval/night_A2_cases.csv --name night_A2_test
# unknown samples (no references, predictions only); targets CSV columns: png_path, nc_path, dx_A_per_px
python scripts/run_eval.py --predictor agent --generator --input png --cases-csv <targets.csv> \
  --allow-nonplanar --name meteorites
# offline: final tables, calibration, baselines, figures; 3-D structures of the top candidates
python scripts/final_report.py --figures
python scripts/export_structures.py         # -> results/final/structures/<run>/<case>.sdf/.xyz
```
Useful flags: `--no-current` (ignore the current map), `--allow-nonplanar` (keep sp3 ring carbons),
`--keep-grids` (keep ppafm force grids, several GB per candidate).

## Results at a glance

Documentation: https://docs.google.com/document/d/17NDz8YCHU0VbSpUeIbD7C4s9gVcDzGTEEoiamQPe7jc
Dashboard : https://htmlpreview.github.io/?https://github.com/Swathidutt/hrafm-1.4/blob/main/demo/interactive.html

| | result | n | notes |
|---|---|---|---|
| **v1.0, locked test** — agent (Claude + generator + physics), open set | **8/30 (12–46 %)** | 30 exact | `results/final/results.md` |
| v1.0 — size-only baseline, open set | 0/30 | 30 exact | |
| v1.0 — physics-only, closed set of 3 | 23/30 (58–90 %) | 30 exact | |
| *v1.1, post-hoc* — physics-only LJ-only, closed set of 3 | 25/30 (65–94 %) | 30 exact | `results/v1.1/closed_set_test_lj.md` |
| *v1.1, post-hoc + informed* — agent on TOAT family, LJ-only + bridged generator | 0/15 (truth in pool 3/15) | 15 exact | `results/v1.1/afternoon_summary.md` |
| *v1.1, dev* — closed set, DFT ESP charges vs LJ-only | 14/28 vs 20/28 | 28 dev | `results/v1.1/closed_set_dev_dft.md` |
| *v1.1, dev* — halogen side-group sites (TOAT-Cl-2Br), es / lj / dft | 0/12 (OH picked every time) | 2 cases × 2 sites × 3 modes | `results/v1.1/oracle_dev_toat_dft.md` |
| Cost | USD 0.033 per molecule (test split mean) | | cost guard ledger |

v1.0 is the locked submission (tag `v1.0`). v1.1 rows were run after the v1.0 test results were known
(post-hoc); dev rows are dev only. Expert = agreement with Zahl, not truth.

## Results (test split, 30 exact references + 4 expert references)

Test cases were never used for tuning. 95 % Clopper-Pearson intervals. Full tables: `results/final/results.md`.

| method | H2Pc | TOAT | TOAT-Cl-2Br | all exact (95 % CI) |
|---|---|---|---|---|
| **agent** (Claude + generator + physics), open set | 8/15 (27–79 %) | 0/7 (0–41 %) | 0/8 (0–37 %) | **8/30 = 27 % (12–46 %)** |
| size-only, open set (library of 186 structures) | 0/15 | 0/7 | 0/8 | 0/30 (0–12 %) |
| chance, closed set (shuffle, 20 seeds) | 48 % | 19 % | 21 % | 34 % |
| physics-only (ppafm), closed set of the 3 test molecules | 11/15 | 7/7 | 5/8 | 23/30 = 77 % (58–90 %) |

*Open set:* the method may answer any structure. *Closed set:* it picks among the 3 molecules in the test
set, which is a prior the agent does not get and that unknown samples do not offer.

- The agent is **not above closed-set chance** overall (27 % vs 34 %). It beats the open-set size-only baseline.
- The physics comparison is strong when the true structure is among the candidates (23/30). **The weak link
  is generating the right candidate**, not judging it.
- Expert references (Zahl's coal-tar-pitch carbon cores, which measure agreement with Zahl, not ground
  truth): 0/4 (0–60 %).
- Confidence: stated mean confidence is 0.82 at 27 % accuracy (ECE 0.60). Platt scaling fitted on dev lowers
  test ECE to 0.25 (`results/final/calibration.json`).

**Cost and time per molecule** (34 test cases, Claude Sonnet 5.5): mean **$0.033** (median $0.031, max
$0.053), about $1.11 for the whole test split; mean 8.6 min wall-clock per molecule, mostly ppafm on a laptop CPU.

**Meteorite results** (unknown samples, hypotheses only): [`docs/meteorite_results.md`](docs/meteorite_results.md).

Figures for slides: `results/final/fig_H2Pc_correct.png`, `fig_TOAT_wrong.png` (experiment | simulation |
difference) and `fig_reliability_test.png`.

## Limitations
- **TOAT:** the agent reads TOAT as a triphenylene-like core, and on those images **the physics score also
  prefers the triphenylene-like structure** over the true TOAT (e.g. TOAT_exp-187: 0.634 vs 0.503). A better
  generator alone would not fix this; the comparison itself is ambiguous there.
- **Confidence does not separate right from wrong:** AUROC on test is 0.585 (agent confidence) and 0.58
  (physics margin). On dev both were 1.0, so dev could not choose between them.
- **Small dev set:** 6 dev cases (12 points from two runs) for calibration and signal choice. The Platt fit
  depends on how p = 1.0 is clipped, and it under-states H2Pc confidence on test.
- Only 3 molecules in the exact test set, so per-molecule CIs are wide.
- **Meteorites:** of 15 meteorite scans, 3 gave no structured answer (failed parse: Meteorite-02b scans 684-686)
  and the agent abstained on 6; median whole-structure confidence 0.10. No reference structures exist, so
  meteorite outputs are hypotheses only (see `docs/meteorite_results.md`, `docs/METEORITE_TARGETS.md`).
- **Current map ablation not run:** the tunnelling-current map is used when it can be located (28/30 exact
  test cases), but we have no on/off comparison (`--no-current`), so its effect is unknown.
- Exported 3-D structures (`export_structures.py`) are force-field geometries, not adsorption geometries.

## Repo layout
| Path | What |
|---|---|
| `src/hrafm/io.py` | Loaders: GXSM .nc, .npy/.npz, PNG (burned-in label masked) |
| `src/hrafm/analysis.py` | Preprocessing, segmentation, LoG filters, match_score, current-map location |
| `src/hrafm/generate.py` | Candidate generator (cores → side-group variants + library, size/planarity filters) |
| `src/hrafm/simulate.py`, `rank.py` | SMILES → 3-D → ppafm images; ranking with softmax probabilities |
| `src/hrafm/agent.py` | Claude tool-use loop (expand_and_rank, rank_candidates, simulate_and_compare) |
| `src/hrafm/evaluate.py` | Scoring (InChIKey / carbon core), CIs, calibration, chance baseline |
| `src/hrafm/cost_guard.py` | Budget ledger for every API call |
| `scripts/run_eval.py` | Main harness; `final_report.py`, `export_structures.py` offline reports |
| `references/` | Known molecules, Zahl's pitch structures, benchmark split |
| `results/final/` | Submitted tables, figures, structures |

## Credits & references
- ppafm, the Probe-Particle Model: https://github.com/Probe-Particle/ppafm (MIT)
- Frye-Jones et al., *Planet. Sci. J.* 7 (2026), doi:10.3847/PSJ/ae9a8d (Murchison & Aguas Zarcas)
- Arias, Zhang, Zahl, Hollen, *J. Phys. Chem. A* 127, 6116 (2023): autonomous HR-AFM imaging
- Schuler et al., *Energy & Fuels* 31, 6856 (2017): heavy-oil mixtures by AFM
- Alldritt et al., *Sci. Adv.* 6, eaay6913 (2020): deep-learning structure discovery in AFM

License: MIT. The hackathon requires that all code, data and results be open.
