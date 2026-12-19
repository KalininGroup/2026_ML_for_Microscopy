# Submission — challenge 1.18 "Can we trust the atoms?"

Deliverables asked by the official [submissions page](https://kaliningroup.github.io/mic_hackathon_3/submissions/). One submission per team.

**Deadline:** December 17, 2026, 11:59 PM EST.

| # | Official requirement | Where | Status |
|---|---|---|---|
| 1 | Short video (~2 minutes) | Script: [`VIDEO_SCRIPT.md`](../VIDEO_SCRIPT.md) | Script final; to record |
| 2 | 1–2 page project summary | [`SUMMARY.md`](../SUMMARY.md) | Final numbers in; affiliations pending |
| 3 | Public link to the final code, with a README | This repository at a pinned commit; root [`README.md`](../README.md) | Pin the commit once the texts are final |

`predictions/` holds our predictions in the challenge format for each final test set (`predictions_ours_experimental_test.csv`, `predictions_ours_ladder_test.csv`, `predictions_ours_wei_test.csv`), written by the single final evaluation (`run_final.py`). Scores and tables: [`final_results/`](../final_results/).

**Final results (F1 / position error):** 10 experimental images 0.964 / 0.210 px (Gaussian 0.927 / 0.261); synthetic test 0.992 / 0.275 px (Gaussian 0.956 / 0.461); Wei 0.858 / 0.466 px (Gaussian 0.583 / 0.762).

Form fields:
- **Team:** Tilcayos
- **Challenge:** 1.18 — Can we trust the atoms?
- **Code link:** `https://github.com/fznumber/reto-trustworthy-atoms/tree/<PINNED-COMMIT>`
- **Approach (short):** AtomDuo — two small Restormers (one cleans the image, one marks the columns) averaged, trained with noise that imitates the real scan trace and fine-tuned on unlabelled real frames against redrawing erased columns; the unmodified official finder; a per-atom confidence from 20 raw-image checks with green/red flags. No atom is deleted.
