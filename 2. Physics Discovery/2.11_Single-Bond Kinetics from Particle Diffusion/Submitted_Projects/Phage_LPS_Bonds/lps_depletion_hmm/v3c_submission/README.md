# Second solution (v3c)

A complete answer for the 150 movies, made of two parts:

| Part | Source |
|---|---|
| Bonds, `D_anchor`, `kon`, `N` in `data/`, and the sum `koff + kdig` | the LPS-depletion HMM of this folder, at commit `0431caa` |
| `N` of the test movies, and the split of the sum into `koff` and `kdig` | the rules of [`v1_hmm/`](../../v1_hmm/) |

The model's own split did not pass its internal check at that commit, so we used the v1 rule.

## Results on the example movies

| | v5 | **v3c** |
|---|---|---|
| Bonds, exact | 55.8 % | **56.0 %** |
| `kon`, mean \|log10\| error | 0.022 | **0.011** |
| `koff` | 0.087 | **0.081** |
| `kdig` | **0.030** | 0.038 |
| `D_anchor` | 0.006 | **0.004** |
| `kon` ratio C08/C09, expected 6 | 3.1 | **6.1** |

With three movies, differences this small are not conclusive, except for the last row, which uses no
answers. `koff` and `kdig` look better than they are, because the split comes from the same example movies.
Without C08, the comparison between conditions slightly favours v5.

## Files

| File | Content |
|---|---|
| `resultados/bonds_data.zip`, `bonds_test.zip` | the bonds at every position: 150 movies, 56,212,606 rows (125 MB) |
| `resultados/params_data.csv`, `params_test.csv` | the constants and `N` |
| `resultados/puntuacion_ejemplos.txt` | output of the official `score.py` |
| `comparar.py`, `combinar.py`, `control_n.py` | comparison with v5, combination of the two parts, check of `N` |
| `config/`, `parches/` | `N` and `kdig = 0` of the test movies from v1, and two patches to the model |
| `run_v3c.sh` | rebuilds the whole answer on one computer |

## Rebuild it

```bash
pip install "numpy>=2" scipy pandas pyarrow numba joblib threadpoolctl tabulate     # Python >= 3.12
P1_DATOS=/path/to/Phage_tracking_kinetics_hackaton/public  bash lps_depletion_hmm/v3c_submission/run_v3c.sh
```

The script extracts the model at commit `0431caa`, applies the patches, fits every movie, computes the LPS
depletion, applies the v1 split and writes the submission. It can be resumed.
