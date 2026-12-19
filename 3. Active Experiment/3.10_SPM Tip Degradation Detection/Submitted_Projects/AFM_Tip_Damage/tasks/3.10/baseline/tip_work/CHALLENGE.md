# 3.10. SPM Tip Degradation Detection

**Lead:** Mohtadin Hashemi  
**Status:** Frozen v1.0 (Gate G1 — full technical spec in `workstreams/WP1_challenge_spec/SPEC_challenge_3_10.md`)

## Challenge

Develop an online (streaming) algorithm to detect scanning probe microscopy (SPM/AFM) tip degradation during scanning using the **minimum number of scan lines** after degradation onset—without requiring the full image—and reconstruct an updated tip–sample contact model accounting for the degraded tip.

## Input

- **SPM digital twin / emulator:** An open, scriptable Python forward simulator (line-by-line Villarrubia morphological dilation) that scans synthetic and experimental topographies row-by-row starting from an ultra-sharp bio-AFM probe ($R_0 = 2.0\text{ nm}$, cone half-angle $\alpha = 15^\circ$) while dynamically evolving probe geometry and realistic AFM confounders. The emulator also supports requesting a **$90^\circ$ perpendicular diagnostic scan** of the same sample (swapping fast/slow scan axes while keeping the physical tip fixed in lab coordinates) to help distinguish tip degradation from fast-scan feedback artifacts or anisotropic sample features (`D-012`).
- **Labeled benchmark dataset (`250` scans: `150` train / `50` val / `50` hidden test):** Paired **`1024 x 1024 px` height trace + retrace** float32 maps (in nm) at **`1 nm/px`** ($1.024\ \mu\text{m}$ FOV) and **`5 nm/px`** ($5.12\ \mu\text{m}$ FOV), covering DNA, bacteria, geometric nanostructures, mixed scenes, and conventional (non-HS-AFM) experimental scans from [`Heath-AFM-Lab/afMLevel-data`](https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data) (CC-BY-4.0), balanced across 5 classes:
  1. **Clean (negative control):** Constant nominal tip with realistic drift, bow, $1/f$ line noise, sensor noise, and trace/retrace parachuting.
  2. **Gradual blunting:** Progressive apex radius growth $R(y)$ starting at $y_0$.
  3. **Abrupt fracture / crash:** Step jump in apex radius and/or flattened chisel apex at $y_0$.
  4. **Double / multi-tip formation:** Secondary offset apex producing consistent ghost features from $y_0$.
  5. **Contamination / debris pickup:** Randomly selects one of **10 distinct debris shapes/types** at onset line $y_0$ (strictly between 10% and 90% of the scan, i.e., lines `103`–`921` in a `1024`-line image); once induced, the artifact and selected debris shape persist for the entire scan session (`D-013`).
- **Ground-truth metadata (`train`/`val` splits):** Onset scan line $y_0$, degradation class, per-line tip radius $R(y)$, pre/post 2D tip kernels $T_y(u, v)$, and true underlying surface $S(x, y)$.

## Expected Output

1. **Early-detection model:** A strictly causal streaming detector (`step(y, row_trace, row_retrace)`) that outputs a degradation probability $p(y)$ and class probabilities using only scan lines $0 \dots y$, flagging onset $\hat{y}_0$.
2. **Tip–sample contact reconstruction:** An estimated post-onset tip geometry $\hat{T}(y)$ (effective apex radius $\hat{R}(y)$ / 2D tip map) and deconvolved surface estimate $\hat{S}(x, y)$.

## Evaluation Criteria

- **Detection latency:** Median and mean scan lines after onset ($\hat{y}_0 - y_0$, with missed or premature triggers penalized by $N_y - y_0$) at false-alarm rate $\text{FAR} \le 5\%$ on clean scans.
- **Classification accuracy:** Macro-F1 across all 5 degradation classes.
- **Reconstruction fidelity:** Post-onset effective tip-radius RMSE (nm) and deconvolved surface height RMSE (nm) against ground truth $S(x, y)$.
