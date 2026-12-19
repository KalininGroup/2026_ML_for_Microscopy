# START HERE — PhysSTEM-Recon (Task 2.8) final submission

Branch `final-submission` of https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction

## Final deliverables
The report, the slides and a link to the video are in [`00_FINAL_DELIVERABLES/`](00_FINAL_DELIVERABLES/). The 12 numbered figures and their physical meaning are listed in the repository [`README.md`](../README.md).

## Which file do I need?
| If you need to… | Open |
|---|---|
| Understand the whole project in 10 minutes | [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md), then [`02_RESEARCH_KNOWLEDGE_BASE/MASTER_RESEARCH_REPORT.md`](02_RESEARCH_KNOWLEDGE_BASE/MASTER_RESEARCH_REPORT.md) |
| Write the 1–2 page report | [`04_REPORT_WRITING_KIT/`](04_REPORT_WRITING_KIT/) |
| Make slides or the 2-minute video | [`05_SLIDES_AND_VIDEO_KIT/`](05_SLIDES_AND_VIDEO_KIT/) |
| Get figures | [`03_RESULTS_AND_FIGURES/figures/`](03_RESULTS_AND_FIGURES/figures/), with captions in `figure_captions/` |
| Get numbers | [`03_RESULTS_AND_FIGURES/master_metrics.csv`](03_RESULTS_AND_FIGURES/master_metrics.csv) and `test_aggregate_metrics.csv` |
| Run or check the model | [`01_COMPETITION_SUBMISSION/README.md`](01_COMPETITION_SUBMISSION/README.md) |
| Use Claude to help you | [`CLAUDE_READ_FIRST.md`](CLAUDE_READ_FIRST.md) |
| Check that a sentence is allowed | [`07_SCIENTIFIC_INTEGRITY/`](07_SCIENTIFIC_INTEGRITY/), and section 4 of `CLAUDE_READ_FIRST.md` |

## Model weights and predictions
- **Predictions (submitted):** [`01_COMPETITION_SUBMISSION/predictions/`](01_COMPETITION_SUBMISSION/predictions/) contains `independent_run_352.jsonl`, `submission_independent_run.csv.zip` and `SHA256SUMS`.
- **Weights:** the complete frozen package (LightGBM 2209 booster, H3 ExtraTrees, template library, runtime, vendored dependencies; 143 files) is distributed as a GitHub **Release** asset, not in git:
  - https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/releases/tag/physstem-recon-final-v1
  - `Final_Competition_Frozen.zip`, 37.9 MB, sha256 `6170c6c7fee494f2160fb55fff8840ed21a053497b1d0e681c0252a49357e607`

  The per-file hashes are in [`01_COMPETITION_SUBMISSION/model_weights/README.md`](01_COMPETITION_SUBMISSION/model_weights/README.md).

### Reproduce end to end (macOS x86_64; verified)
```bash
# downloads the Release zip, checks its sha256 and all 143 file hashes, extracts id/question/image only,
# runs inference (2 processes), writes submission.csv.zip and runs the official format validator
PYARROW_PY=/path/to/python-with-pyarrow>=20 \
bash 01_COMPETITION_SUBMISSION/run_inference/run_inference.sh /path/to/test-00000-of-00001.parquet physstem_run
# expected: inner CSV sha256 7395c3559b459095b17a3a1110236778eaf632dba7fea1c4744292f769f6750b
```
Manual download only: `curl -LO https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/releases/download/physstem-recon-final-v1/Final_Competition_Frozen.zip`, then `shasum -a 256 Final_Competition_Frozen.zip` (should be 6170c6c7…e607). Full run takes about 11.5 s per sample per process.

We re-ran inference from the extracted Release copy and got bit-identical outputs (3/3 test inputs and 3 Training inputs). On Linux, the vendored macOS dependencies must be replaced (`pip install lightgbm==4.7.0 xgboost==2.1.4`); this is untested.

## Rules every teammate must keep
1. JARVIS StructureMatcher 0.0389 is **dimensionless**. Never write "0.0389 Å".
2. Cartesian mean/median values are over **registered** structures only (343/352).
3. The test evaluation was run **once, locally, without formal authorisation**. The organisers have not replied about test-answer access. Never write "officially approved" or "test set completely untouched".
4. Do not claim "first place" or "state of the art"; neither has been verified.
5. F2, ML2/ML400/ML800, the GNN and Phase VIII methods are **not** part of the final model.
6. No official test truth images or per-sample test errors may appear in any public material.
7. Write 待补充 rather than invent anything (e.g. teammates' contributions).
