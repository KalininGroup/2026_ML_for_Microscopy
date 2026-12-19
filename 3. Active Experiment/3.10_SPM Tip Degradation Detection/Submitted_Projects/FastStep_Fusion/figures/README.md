# figures/ — captions and provenance

All figures were produced from the real detector / baseline / earlier v6 run outputs on the
public validation split. No organizer data files are redistributed; only rendered figures are
shipped. The same four PNGs are embedded in [docs/Final_Report.pdf](../docs/Final_Report.pdf);
editable source and the figure scripts are in [docs/report_source/](../docs/report_source/).

| file | caption |
|---|---|
| `fig1_method.png` | **Method.** Four causal evidence streams (morphology, step physics, row sequence, double-tip correlation) feed one shared exceedance map into the calibrated probability `p_deg(y)`; the alarm is the first line with `p_deg >= tau = 0.1994`; a classifier names the damage at that line and a post-scan stage reconstructs tip radius and surface. Equations are typeset from the constants in `docs/DETAILED_RESULTS.md` section 7. |
| `fig2_streaming_example_val029.png` | **Hero.** Validation scan `val_029` (abrupt fracture at line 185, 1 nm/px). Top: raw trace rows 130–320 with the onset line and baseline alarm, plus the row-mean profile showing the +3.7 nm step at line 185. Bottom: online degradation probability `p_deg(y)` of the official baseline (τ = 0.500, alarm at line 256, latency +71) and our detector (τ = 0.199, alarm at line 185, latency 0). Arrays are the same ones used by the official scorer. |
| `fig3_results_panel.png` | **Validation results.** (a) Valid detections (16 → 31 of 40), median latency (184 → 1 line, log scale) and five-class macro-F1 (0.251 → 0.639) for the official baseline vs our detector. (b) Per-class F1 read directly from the official scoring JSON `reports/v7_2_official_results.json` (`val.f1_by_class`, checked against the confusion matrix): clean 0.67, blunting 0.74, fracture 0.67, double tip 0.42, debris 0.71; valid counts 7/9/7/8 of 10 (clean correct 8/10). |
| `fig4_reconstruction_and_failures.png` | (a) Reconstructed vs true effective tip radius for `val_021` (blunting, onset 831): RMSE 0.89 nm vs 1.46 nm for the official baseline. (b) Deconvolved surface vs truth on `val_040` (fracture, 5 nm/px): RMSE 1.48 nm, r = 0.998. (c) The two validation clean scans that false-alarm: `val_001` (alarm line 168, peak 0.90 at line 474) and `val_024` (alarm line 273, peak 0.43 at line 514). |

Notes:
- `fig2` shows the timing behaviour directly: for `val_029` our detector's alarm coincides with
  the injected onset (latency 0 lines) while the official baseline fires 71 lines later.
- `fig3` includes the lower-scoring cases: holdout clean false alarms 4/16 and double-tip F1 0.421.
- `fig4c` shows the two validation clean false alarms at their true scale; `p_deg` can exceed τ
  well after an earlier alarm, and it can decay again.

The underlying preview data for these panels were extracted from the frozen run outputs
(`runs/v7_2_val`, baseline `pred_val`) and the public validation manifest/truth; those arrays
are not part of this repository beyond the compact `examples_small.npz` used to redraw the
figures in `docs/report_source/data/`.
