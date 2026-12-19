# v1: splitting koff and kdig, and N of the test movies

The model is the one of v0. v1 changes two decisions that v0 made blindly. Full notes in Spanish:
[`README_es.md`](README_es.md).

| | v0 | v1 |
|---|---|---|
| Share of `kdig` in `koff + kdig` | 54.8 % everywhere | 0 in conditions C04 and C12, 64 % in the rest |
| `N` of the test movies | 6 for all | 18 for the 10 movies that look like C01 or C03 |

Both need to know which condition a test movie comes from. A **random forest** with 21 features of each
movie, trained on the 75 movies with a known condition, finds it. Leaving one movie out, it gets the
"no digestion" group right in 98.7 % of the movies and `N` in 97.3 %.

## Results on the example movies

Bonds do not change. Mean \|log10\| error of the constants:

| | `kon` | `koff` | `kdig` | `D_anchor` |
|---|---|---|---|---|
| v0 | 0.141 | 0.290 | 0.707 | 0.046 |
| **v1** | 0.141 | **0.167** | **0.031** | 0.046 |
| v1, without the movie being scored | 0.141 | 0.342 | 0.510 | 0.046 |

**Read `koff` and `kdig` with care.** The 64 % and the "no digestion" rule come from the same three movies
used to score, and only one of them has `kdig = 0`. Extending the rule to C04 is a bet: C04 behaves like
C12, but no example confirms it. All later versions use this split or start from it.

## Files and use

| File | What it does |
|---|---|
| `clasificar.py` | features, random forest, validation and decisions for test |
| `armar_v1.py` | scores the examples and writes the submission |
| `resultados/` | answers, features and classifier output |

```bash
python3 v1_hmm/clasificar.py      # needs the v0 fits with N = 6 and N = 18
python3 v1_hmm/armar_v1.py
```
