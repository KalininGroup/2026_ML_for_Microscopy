# submission/

> **Not submitted.** These are the answers of the later version of this model (v5 of this folder), with its own
> split of `koff` and `kdig`. The answers the team submitted are in
> [`../v3c_submission/resultados/`](../v3c_submission/resultados/) (second solution) and
> [`../../v6_hmm/resultados/`](../../v6_hmm/resultados/) (main solution).

Generated answer folder for challenge 2.11. Everything here except this README is produced by
code. The kinetic answers (`params_data.csv`, `params_test.csv`) and `manifest.json` are
versioned so that they can be read in the repository; `bonds/` (150 files, about 580 MB) is
git-ignored. Format (from the dataset README; details in `docs/06-submission.md`):

```
params_data.csv        movie_id, kon, koff, kdig, D_anchor, n_binders — 75 rows, order of
                       submission_template_data.csv
params_test.csv        same, 75 rows, order of submission_template_test.csv
bonds/<movie_id>.csv   track_id, frame, bonds — one file per data and test movie (150),
                       one row per row of that movie's tracks file
```

Units: kon, koff, kdig in 1/s; D_anchor in µm²/s; bonds is an integer in 1…N.

`n_binders` is N (6 or 18), an optional column that `score.py` scores only if the organisers'
answers carry it. `manifest.json` says which version is installed, from which code, and the
validation result.

Do not edit these files by hand. Regenerate them with the pipeline, which validates before it
installs (an invalid version never replaces this folder):

```bash
scripts/py scripts/make_submission.py --version <version>
```
