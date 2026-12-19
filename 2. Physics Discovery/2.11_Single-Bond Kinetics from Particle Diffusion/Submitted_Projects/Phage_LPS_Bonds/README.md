# Single-bond kinetics from bacteriophage diffusion

**Challenge 2.11 · ML for Microscopy Hackathon 3 · UMSS site, Cochabamba, Bolivia**

From the motion of phages on a membrane we infer how many bonds each particle holds at every moment, and
the constants that govern those bonds: `kon`, `koff`, `kdig` and `D_anchor`.

> **Start here:** [`summary/SUMMARY.md`](summary/SUMMARY.md), the two-page summary with figures. Then the two notebooks:
>
> - [`summary/01_method.ipynb`](summary/01_method.ipynb): **how we solved it**. The data and what we measured, the
>   model, one movie fitted live with the submitted code, every model we tried, why v6, how good the answers are
>   and the limits.
> - [`summary/02_analyze_your_movie.ipynb`](summary/02_analyze_your_movie.ipynb): **our model on your file**. Give it
>   a `.parquet` of tracks and it returns the bonds at every position and the constants, in the submission format,
>   with plots and a viewer of the movie coloured by its bonds.
>
> Task: [`CHALLENGE.md`](CHALLENGE.md). The development record (the model written in code piece by piece, one test
> movie step by step, an interactive notebook, Spanish copies) is in [`summary/more/`](summary/more/).

## Two solutions, one submission

| | Main: v6 | Second: LPS-depletion HMM (v3c) |
|---|---|---|
| Folder | [`v6_hmm/`](v6_hmm/) | [`lps_depletion_hmm/`](lps_depletion_hmm/) |
| Bonds, exactly right | **56.5 %** | 56.0 % |
| `kon`, mean \|log10\| error | 0.016 | **0.011** |
| `koff` / `kdig` | 0.090 / **0.033** | **0.081** / 0.038 |
| `D_anchor` | 0.005 | **0.004** |
| `kon` ratio C08/C09, expected 6 | 6.4 | **6.1** |

Scores come from the organisers' `score.py` on the example movies: three with known bonds and three with
known constants. Both solutions are hidden Markov models that follow how LPS runs out during the movie. They
have separate code, but both start from the v1 rule that splits `koff` and `kdig`.

The last row needs no answers. It is the ratio of `kon` between two conditions of `data/`, each taken as the
geometric mean of its five replicas, here and in every table of the repository. C08 has six times the LPS of C09,
and `kon` includes the LPS concentration, so the ratio should be 6 if the two conditions differ in nothing else;
the statement warns that conditions can also differ in ways it does not list. With medians instead, the same
ratio is 6.7 for both solutions.

The second solution takes its bonds, `D_anchor`, `kon` and the sum `koff + kdig` from its own model, and the split
and the `N` of the test movies from v1. Its folder also holds a later version of that model, with its own split:
that folder calls it "v5" (it is not [`v5_hmm/`](v5_hmm/)), its answers are in `lps_depletion_hmm/submission/`,
and we did **not** submit it.

## Folders

| Folder | What it is |
|---|---|
| [`summary/`](summary/) | two-page summary, the two notebooks, figures and the scripts behind them |
| [`submission/`](submission/) | **the answer, laid out as [`CHALLENGE.md`](CHALLENGE.md) asks**: `params_data.csv`, `params_test.csv` and `bonds/<movie_id>.csv` for the 150 movies. It is the answer of the main solution, v6: the same values as in `v6_hmm/resultados/`, with the bonds unzipped and the constants without the optional column `n_binders` |
| [`v6_hmm/`](v6_hmm/) | **main solution**, with an [interactive viewer](v6_hmm/visor/) |
| [`lps_depletion_hmm/`](lps_depletion_hmm/) | **second solution**; its answers are in [`v3c_submission/`](lps_depletion_hmm/v3c_submission/) |
| [`v5_hmm/`](v5_hmm/) | corrected diffusion law |
| [`v2_hmm/`](v2_hmm/) | diffusion scale for each particle, exact fit of the rates |
| [`v1_hmm/`](v1_hmm/) | split of `koff` and `kdig`, and `N` of the test movies |
| [`v0_hmm/`](v0_hmm/) | the first hidden Markov model |
| [`tested_models/`](tested_models/) | the other models we tried |
| [`results_data/`](results_data/) | the bonds at every position of v0, v1, v2 and v5, in the submission format (not needed to run anything) |
| [`challenge_material/`](challenge_material/) | material of the event: the agenda, a project checklist and the slides that present the challenge |

The versions build on each other: v6 starts from the results of v5 and v1, so the folders stay together.
The fit **never reads the true bonds**.

The numbers skip v3 and v4. Those two attempts were set aside and are in `tested_models/`:
v3 is [`hmm_pair_emission/`](tested_models/hmm_pair_emission/) and v4 is [`npe_sbi/`](tested_models/npe_sbi/).
Neither is v3c, the label of the second solution, which is another model.

## Download

```bash
git clone https://github.com/willymenacho/Single_bond_kinetics.git
```

That gets everything, about 1.4 GB. Most of it is two sets of bonds that nothing needs to run:
[`submission/bonds/`](submission/bonds/), the v6 bonds with one CSV per movie (610 MB; the same bonds are zipped in
`v6_hmm/resultados/`), and [`results_data/`](results_data/), the bonds at every position of the earlier versions
(v0, v1, v2, v5; 440 MB). To leave both out:

```bash
git clone --filter=blob:none --no-checkout --single-branch https://github.com/willymenacho/Single_bond_kinetics.git
cd Single_bond_kinetics
git sparse-checkout set --no-cone '/*' '!/results_data/' '!/submission/bonds/'
git checkout main
```

The answers we submit stay in: `v6_hmm/resultados/` and `lps_depletion_hmm/v3c_submission/resultados/`, with the
bonds zipped, and the constants of v6 in `submission/`. `git sparse-checkout disable` brings the two folders back
when you need them.

## Run it

You need the dataset. Point `P1_DATOS` at its `public/` folder. Each solution rebuilds its whole answer on one
computer with one script:

```bash
pip install -r v6_hmm/requirements.txt
P1_DATOS=/path/to/Phage_tracking_kinetics_hackaton/public  bash v6_hmm/run_v6.sh                       # main
P1_DATOS=/path/to/Phage_tracking_kinetics_hackaton/public  bash lps_depletion_hmm/v3c_submission/run_v3c.sh  # second
```

The main solution takes about 14 CPU hours, roughly 2 h on 8 cores. The answers are written in the format the
organisers ask for: `params_data.csv`, `params_test.csv` and `bonds/<movie_id>.csv`.

**The notebooks.** `pip install -r requirements.txt` installs what they need. Both are written and run from top
to bottom by their scripts, which also need `nbformat` and `nbclient` (in `requirements-dev.txt`) and lay out the
code cells with `ruff` when it is installed. Each fits one example movie live, in 2 to 5 minutes on one core:

```bash
export P1_DATOS=/path/to/public
python3 summary/scripts/build_method.py
python3 summary/scripts/build_analyze.py
```

To use the model on your own movie, open `summary/02_analyze_your_movie.ipynb`, edit its first code cell and run it
all. The saved copy shows a `.parquet` file with every input given; `python3 summary/scripts/check_analyze_paths.py`
runs the same notebook on a `.csv` file with `N` and the other inputs left out, and checks the answer (about five
minutes).

## Data and licence

The data are not in this repository. They are the public data set of the challenge:

> Conca, D. V., & Bally, M. (2026). *Questions Hackaton December 2026* [Data set]. Zenodo.
> <https://doi.org/10.5281/zenodo.24957323>. Licence CC BY 4.0.

We use its folder `Phage_tracking_kinetics_hackaton/public`. Our answers (`params_*.csv` and the bonds of the 150
movies) are derived from it and are published here, in the folders listed above. The material of the challenge
kept in `CHALLENGE.md`, `challenge_material/` and `lps_depletion_hmm/docs/challenge/` (its texts and the
organisers' `score.py`) belongs to its authors.

Our code is under the MIT licence: see [`LICENSE`](LICENSE).

## Languages

The two solutions, `summary/` and this README are in English; `summary/more/es/` holds a Spanish copy of the
development and inference notebooks. The longer notes of v0–v5 (`README_es.md`) and of the models in `tested_models/` are in Spanish, as are
the code comments of v0–v5.
