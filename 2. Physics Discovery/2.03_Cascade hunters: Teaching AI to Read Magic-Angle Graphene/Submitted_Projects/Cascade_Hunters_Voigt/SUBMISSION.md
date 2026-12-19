# Submission checklist (task 2.3, Cascade hunters)

## Upload / paste
- **Prediction file for the organisers' form:** `predictions/submission_test.csv` (240 rows: `id,theta,eps,w0w1,theta_sigma,eps_sigma,w0w1_sigma`). If the form rejects σ columns, use `predictions/submission_test_nosigma.csv`.
- Project summary: `SUMMARY.pdf` (2 pages).
- Video: `video/video.mp4` (120 s, 8 slides). It is **silent with captions**. A narration you can record over it is in `video/script.md`.
- Headline to paste: "On 60 simulated maps in the labelled dev split, the CNN scored 1.000 versus 0.833 for the baseline. Each tier had 20/20 near hits (two-sided exact 95 % interval 0.83–1.00 per tier). The hidden test score is unknown." Do not call it a test score.

## Links you still have to create
- [ ] Public GitHub repository from this folder (do not include `cache/` or the data)
- [ ] Video upload link (e.g. YouTube unlisted)
- [ ] Team name: replace every `Maximal Intelligence` (README, SUMMARY, LICENSE) and rebuild the PDF with `solutions/_tools/make_pdf.sh SUMMARY.md SUMMARY.pdf`

## Decisions for you
- [ ] **Confirm the LICENSE** (MIT, holder Maximal Intelligence).
- [ ] **xiao2026 and yu2022 data are not openly licensed.** No raw data and no figure containing anything derived from them is shipped (figures regenerated with open-licence data only). **Still included, your decision:** numbers fitted to these two datasets in the README table, SUMMARY and `predictions/real_fits/*`, `predictions/features_compare.json`, `results/results.json`. Either ask J. Xiao / S. Ilani and J. Yu / B. Feldman, or delete those rows and files before publishing. Do not publish figures made with `INCLUDE_RESTRICTED=1` without their consent. Also derived from them: the same records in `results/results.json`, the aggregate statements in SUMMARY.pdf page 2 and on video slides 5–6 with their narration ("all three μ(ν) curves", "12 of 20 panels"). If you withhold these results, update all counts and captions and re-render PDF and video; the open-data-only statements are "the Zhang μ(ν) fit picks θ = 1.00°, ε = 10, w0/w1 = 0.7" and "7 of 11 panels fitted".
- [ ] `weights/cnn_seed0.pt` (14 MB) is included so predictions can be re-derived. Remove it if you prefer and point to `run.sh full` instead.
