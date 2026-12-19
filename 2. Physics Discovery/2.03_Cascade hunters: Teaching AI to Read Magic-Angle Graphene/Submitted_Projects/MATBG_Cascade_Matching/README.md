# Cascade Hunters 2.3: calibration-profiled template matching

Entry for Challenge 2.3 of the Machine Learning for Microscopy Hackathon 3 (December 2026).
The two-page summary is [SUMMARY.pdf](SUMMARY.pdf) (source: SUMMARY.md); the slides are in [slides/](slides/).

**Result.** 60/60 official dev items and 600/600 further items from the organisers' public generator (our own seed) are identified exactly (official baseline on dev: 0.833). Both sets come from the same generator and the same 86-map grid; the 240 test answers stay with the organisers.
On real STM data, a misfit alarm shows that no theory map fits, and the branch split at charge neutrality shows why:
with identical model parameters, the fast IPT solver gives 47–49 meV and the CT-QMC solver 27.5 meV; the samples give 46–49 meV.

## Run
```bash
bash run_all.sh        # downloads the pinned package and the dataset, then rebuilds every number and figure
```
Needs Python 3.12, the packages in `requirements.txt`, and one or two CUDA GPUs (we used 2 × RTX A5000, 24 GB).
1.1 to 1.7 s per item on two GPUs: 7 min for the 240 test items. The full `run_all.sh` took 72 min on one RTX A5000 in a clean copy and reproduced `test_predictions.csv` byte for byte (sha256 `f36827…`).

## Files
| Path | What |
|---|---|
| `src/matcher.py` | the method; frozen before dev was opened (sha256 `6c7003fb84ad…`) |
| `src/evaluate.py` | decision rule (near-hit probability, temperature 0.01) and σ |
| `src/run_match.py`, `src/write_submission.py` | test run and submission file |
| `submissions/test_predictions.csv` | 240 test predictions with σ |
| `submissions/real_samples.csv` | least-bad grid point per real panel, spread of the five best maps, misfit alarm |
| `src/make_synth.py`, `src/run_baseline.py` | planted items (public generator, own seed) and the official baseline on them |
| `src/stress.py`, `src/ablate.py` | true-map-removed control, misfit alarm, ablation |
| `src/task3.py`, `src/features3.py`, `src/qmc_gap.py`, `src/gap_table.py` | real data, QMC reference, cascade features (tasks 1 and 3) |
| `src/figures.py` | figures |
| `results/*.json`, `results/*.csv` | outputs; the `.pkl` files are rebuilt by `run_all.sh` |
| `LOG.md` | time-stamped work log |

## Rules we kept
- `twist_angle_deg` is never read by any code. The team saw the authors' angles in the dataset READMEs before the work; no decision used them.
- The set of gate columns present in a file depends on the hidden calibration, so it is a leak. The matcher does not use it. We report it here.
- Dev answers were opened once, after the matcher was frozen.

## Data and credit
Data are not in this repository. The dataset (`omniscale-ai/cascade-hunters` on Hugging Face) and the package (`omniscale-ai/cascade-hunters`, MIT) are by the challenge organisers.
QMC spectra: L. Crippa; cite G. Rai, L. Crippa et al., Phys. Rev. X 14, 031045 (2024), and A. Datta et al., Nat. Commun. 14, 5036 (2023).
Nearest earlier work on moire microscopy: J. A. Sobral et al., Nat. Commun. 14, 5012 (2023); N. Tanksale and T. Stauber, arXiv:2602.18890 (2026).
THF parameters: D. Călugăru et al., arXiv:2303.03429.
Experiments: D. Wong et al., Nature 582, 198 (2020), data doi:10.5281/zenodo.3653524 (CC BY 4.0);
M. Oh et al., Nature 600, 240 (2021), data doi:10.5281/zenodo.5722484 (CC BY 4.0).

Code: MIT licence. Claude (Anthropic) wrote the code and drafted the text under human direction.
