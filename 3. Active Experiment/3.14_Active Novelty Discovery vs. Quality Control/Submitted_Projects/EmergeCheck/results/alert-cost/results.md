# Alert-cost study · archived logs re-scored with a price per nomination

9 arms · 2700 archived episodes · benchmark seeds 4134–4153 and confirmation seeds 52001–52020, never pooled together

**This is a post hoc analysis.** Observations on these same logs motivated it, and the threshold and cost grids were set after seeing them. No acquisition was simulated.

## Findings

- **Discovery metrics do not reward the 0.90 threshold.** Nominating every accepted reading finds 39.8% of the regions with 148.6 nominations per episode. The published threshold finds 39.3% with 55.0. Lowering the threshold can only add credit, so this holds by construction.
- **The rarity score does add value.** With 5 alerts per episode, 33.7% of the rarest readings earn credit against 8.8% of random accepted ones. With 50 alerts it is 21.6% against 8.8%. Equal rarities straddle the 5-alert cut in 60.0% of episodes. Breaking them at random instead of by call order gives 37.3%.
- **A fixed threshold does not carry the same meaning across maps.** On the 1.7 µm map a threshold of 0.99 leaves 0.45 nominations and 0.15 regions per episode, while the 5 rarest readings there find 1.30 regions.
- **Tuning the threshold on other maps is not a safe replacement for 0.90.** At a cost of 0.01 regions per nomination the tuned threshold changes utility by -0.75 [-0.88, -0.62] on the benchmark seeds and -0.73 [-0.92, -0.55] on the confirmation seeds. The whole loss is on the 1.7 µm map, where the threshold chosen on the other two leaves almost no alert. The pooled interval is clearly above zero only at a cost of 0.1. There it nominates almost nothing and its utility, -0.04 and -0.22, is still no better than sending no alert.

These figures use GP + previous QC under mixed faults on the benchmark seeds, pooled over the three maps, unless stated otherwise.

## What was re-scored

Re-thresholding is exact only when the path does not depend on the nomination. In the arms below, a novelty and a common reading update the model identically. At 0.90 every episode reproduces its archived AUC, regions, nominations and false nominations (`reproduction.csv`).

| Seeds | Arm | Quality gate and policy | Episodes |
|---|---|---|---:|
| benchmark | `gp_naive` | GP, no QC | 300 |
| benchmark | `gp_qc` | GP + previous QC | 300 |
| benchmark | `gp_revised_qc` | GP + drift-aware QC | 300 |
| benchmark | `maximin` | Maximin + drift-aware QC | 300 |
| confirmation | `published_gp_qc` | Published GP + QC | 300 |
| confirmation | `ungated_gp` | GP, no QC | 300 |
| confirmation | `spend_rejected` | Rejections spend the bonus | 300 |
| confirmation | `amplitude_free` | Amplitude-free QC | 300 |
| confirmation | `amplitude_free_spend` | Amplitude-free QC + spent rejections | 300 |

Excluded arms:

- `gp_diverse, gp_diverse_threshold, gp_diverse_selective`: A nomination marks its neighbourhood and lowers the acquisition there, so the threshold changes the path.
- `gp_revised_selective`: Nominations enter the exploration value that decides each repeat, so the threshold changes the path.
- `gp_revised_threshold`: Its repeats depend on the artifact score alone, so re-thresholding would be exact. It is left out of scope because repeats can list one position twice, and every included arm reads each position once.

A reading earns credit inside a reference region when no fault was injected. Every other nomination is **unreviewed, not proven wrong**. The published threshold marks about the top 10% of readings, while the reference keeps the top 3% that also form connected regions.

## Threshold sweep · mixed faults

GP + previous QC. Means per episode (`sweep_means.csv`, paired differences in `sweep_paired.csv`).

| Seeds | Threshold | Discovery AUC | Final regions (%) | Regions | Nominations | Without credit (%) | Final regions − 0.90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| benchmark | 0.00 | 0.251 | 39.8 | 1.62 | 148.6 | 90.8 | +0.005 [+0.000, +0.013] |
| benchmark | 0.50 | 0.251 | 39.8 | 1.62 | 116.4 | 88.3 | +0.005 [+0.000, +0.013] |
| benchmark | 0.70 | 0.251 | 39.8 | 1.62 | 94.3 | 85.5 | +0.005 [+0.000, +0.013] |
| benchmark | 0.80 | 0.251 | 39.8 | 1.62 | 79.0 | 82.7 | +0.005 [+0.000, +0.013] |
| benchmark | 0.85 | 0.251 | 39.8 | 1.62 | 67.3 | 79.7 | +0.005 [+0.000, +0.013] |
| benchmark | 0.90 | 0.246 | 39.3 | 1.58 | 55.0 | 75.4 | — |
| benchmark | 0.95 | 0.208 | 33.4 | 1.18 | 34.9 | 68.7 | -0.059 [-0.082, -0.039] |
| benchmark | 0.97 | 0.157 | 27.4 | 0.77 | 21.9 | 72.6 | -0.119 [-0.145, -0.094] |
| benchmark | 0.99 | 0.136 | 24.3 | 0.60 | 9.2 | 51.4 | -0.150 [-0.182, -0.120] |
| benchmark | 1.00 | 0.124 | 22.5 | 0.48 | 5.2 | 33.0 | -0.168 [-0.201, -0.140] |
| confirmation | 0.00 | 0.240 | 36.0 | 1.55 | 147.0 | 88.5 | +0.002 [+0.000, +0.007] |
| confirmation | 0.50 | 0.240 | 36.0 | 1.55 | 114.3 | 85.3 | +0.002 [+0.000, +0.007] |
| confirmation | 0.70 | 0.240 | 36.0 | 1.55 | 93.2 | 81.9 | +0.002 [+0.000, +0.007] |
| confirmation | 0.80 | 0.240 | 36.0 | 1.55 | 78.6 | 78.6 | +0.002 [+0.000, +0.007] |
| confirmation | 0.85 | 0.240 | 36.0 | 1.55 | 68.0 | 75.3 | +0.002 [+0.000, +0.007] |
| confirmation | 0.90 | 0.236 | 35.8 | 1.53 | 55.8 | 70.1 | — |
| confirmation | 0.95 | 0.194 | 28.7 | 1.05 | 35.2 | 62.8 | -0.071 [-0.094, -0.051] |
| confirmation | 0.97 | 0.159 | 23.8 | 0.72 | 21.6 | 64.0 | -0.119 [-0.147, -0.095] |
| confirmation | 0.99 | 0.138 | 20.8 | 0.52 | 10.1 | 44.7 | -0.150 [-0.182, -0.121] |
| confirmation | 1.00 | 0.126 | 18.6 | 0.38 | 6.0 | 29.0 | -0.172 [-0.208, -0.137] |

On the benchmark seeds, each nomination added by dropping from 0.90 to 0 brings 0.0004 regions. Above that cost per nomination, 0.90 beats nominating everything.

| Seeds | Map | Regions at 0 | at 0.90 | at 0.99 | Nominations at 0 | at 0.90 | at 0.99 |
|---|---|---:|---:|---:|---:|---:|---:|
| benchmark | 1d3um | 1.35 | 1.35 | 1.30 | 169.6 | 72.0 | 19.6 |
| benchmark | 1d7um | 2.70 | 2.65 | 0.15 | 101.5 | 26.0 | 0.5 |
| benchmark | 3um | 0.80 | 0.75 | 0.35 | 174.7 | 66.9 | 7.6 |
| confirmation | 1d3um | 1.10 | 1.10 | 1.10 | 178.1 | 82.5 | 22.4 |
| confirmation | 1d7um | 2.55 | 2.50 | 0.05 | 102.8 | 25.6 | 0.6 |
| confirmation | 3um | 1.00 | 1.00 | 0.40 | 160.2 | 59.2 | 7.5 |

## Fixed alert budget · mixed faults

The reviewer receives the K accepted readings of highest rarity once the episode ends. The baseline is K random accepted readings of the same episode, as an exact expectation. Ties go to the earliest call, which uses no truth label. The tie column counts episodes where equal rarities straddle the cut, and the next one shows precision if those ties were broken at random (`top_k_means.csv`, `top_k_paired.csv`).

| Seeds | Map | K | Precision, rarity (%) | Random ties (%) | Random K (%) | Difference (points) | Regions, rarity | Regions, random K | Difference | Ties at cut (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| benchmark | pooled | 5 | 33.7 | 37.3 | 8.8 | +24.9 [+19.2, +30.4] | 0.87 | 0.33 | +0.54 [+0.44, +0.63] | 60.0 |
| benchmark | pooled | 10 | 36.0 | 35.9 | 8.8 | +27.2 [+23.4, +31.0] | 1.12 | 0.50 | +0.61 [+0.50, +0.73] | 65.0 |
| benchmark | pooled | 20 | 31.2 | 31.0 | 8.8 | +22.5 [+20.1, +24.7] | 1.42 | 0.73 | +0.69 [+0.59, +0.80] | 43.3 |
| benchmark | pooled | 50 | 21.6 | 21.6 | 8.8 | +12.8 [+11.1, +14.4] | 1.53 | 1.13 | +0.40 [+0.32, +0.49] | 28.3 |
| benchmark | 1d3um | 5 | 49.0 | 60.9 | 19.2 | +29.8 [+20.4, +38.7] | 1.00 | 0.64 | +0.36 [+0.21, +0.52] | 85.0 |
| benchmark | 1d3um | 10 | 63.0 | 63.7 | 19.2 | +43.8 [+36.2, +50.6] | 1.20 | 0.87 | +0.33 [+0.17, +0.51] | 90.0 |
| benchmark | 1d3um | 20 | 62.5 | 61.8 | 19.2 | +43.3 [+37.8, +48.7] | 1.30 | 1.01 | +0.29 [+0.12, +0.46] | 45.0 |
| benchmark | 1d3um | 50 | 50.2 | 50.3 | 19.2 | +31.0 [+26.1, +35.2] | 1.35 | 1.14 | +0.21 [+0.09, +0.35] | 40.0 |
| benchmark | 1d7um | 5 | 42.0 | 41.9 | 6.3 | +35.7 [+24.3, +47.7] | 1.30 | 0.30 | +1.00 [+0.73, +1.28] | 50.0 |
| benchmark | 1d7um | 10 | 38.0 | 37.1 | 6.3 | +31.7 [+23.9, +39.9] | 1.80 | 0.57 | +1.23 [+1.00, +1.46] | 45.0 |
| benchmark | 1d7um | 20 | 27.7 | 27.7 | 6.3 | +21.5 [+17.6, +25.1] | 2.60 | 1.02 | +1.58 [+1.31, +1.86] | 20.0 |
| benchmark | 1d7um | 50 | 12.5 | 12.5 | 6.3 | +6.2 [+5.2, +7.2] | 2.70 | 1.91 | +0.79 [+0.61, +0.97] | 10.0 |
| benchmark | 3um | 5 | 10.0 | 9.0 | 0.8 | +9.2 [+2.4, +17.1] | 0.30 | 0.04 | +0.26 [+0.07, +0.45] | 45.0 |
| benchmark | 3um | 10 | 7.0 | 7.0 | 0.8 | +6.2 [+2.1, +10.9] | 0.35 | 0.08 | +0.27 [+0.09, +0.46] | 60.0 |
| benchmark | 3um | 20 | 3.5 | 3.5 | 0.8 | +2.7 [+0.8, +4.9] | 0.35 | 0.15 | +0.20 [+0.04, +0.37] | 65.0 |
| benchmark | 3um | 50 | 2.0 | 2.0 | 0.8 | +1.2 [+0.5, +2.0] | 0.55 | 0.34 | +0.21 [+0.04, +0.38] | 35.0 |
| confirmation | pooled | 5 | 36.7 | 38.6 | 10.3 | +26.4 [+21.4, +31.7] | 0.82 | 0.36 | +0.46 [+0.32, +0.60] | 60.0 |
| confirmation | pooled | 10 | 38.0 | 37.5 | 10.3 | +27.7 [+24.1, +31.3] | 1.03 | 0.53 | +0.51 [+0.36, +0.65] | 71.7 |
| confirmation | pooled | 20 | 34.2 | 34.0 | 10.3 | +23.9 [+21.3, +26.2] | 1.32 | 0.72 | +0.60 [+0.43, +0.77] | 41.7 |
| confirmation | pooled | 50 | 25.1 | 25.2 | 10.3 | +14.9 [+13.7, +15.9] | 1.47 | 1.09 | +0.38 [+0.27, +0.50] | 31.7 |
| confirmation | 1d3um | 5 | 65.0 | 72.5 | 23.6 | +41.4 [+33.7, +49.8] | 1.05 | 0.74 | +0.31 [+0.23, +0.43] | 100.0 |
| confirmation | 1d3um | 10 | 74.5 | 72.8 | 23.6 | +50.9 [+44.8, +56.8] | 1.10 | 0.94 | +0.16 [+0.06, +0.31] | 95.0 |
| confirmation | 1d3um | 20 | 71.8 | 71.4 | 23.6 | +48.1 [+44.7, +51.3] | 1.10 | 1.01 | +0.09 [+0.00, +0.21] | 50.0 |
| confirmation | 1d3um | 50 | 60.4 | 60.7 | 23.6 | +36.8 [+34.5, +38.9] | 1.10 | 1.04 | +0.06 [+0.00, +0.15] | 55.0 |
| confirmation | 1d7um | 5 | 39.0 | 37.8 | 6.1 | +32.9 [+22.7, +43.3] | 1.15 | 0.29 | +0.86 [+0.58, +1.14] | 40.0 |
| confirmation | 1d7um | 10 | 33.5 | 33.8 | 6.1 | +27.4 [+19.3, +35.0] | 1.65 | 0.54 | +1.11 [+0.80, +1.41] | 40.0 |
| confirmation | 1d7um | 20 | 26.5 | 26.3 | 6.1 | +20.4 [+15.0, +25.5] | 2.30 | 0.97 | +1.33 [+0.94, +1.76] | 25.0 |
| confirmation | 1d7um | 50 | 12.6 | 12.6 | 6.1 | +6.5 [+4.8, +8.1] | 2.55 | 1.80 | +0.75 [+0.53, +1.00] | 10.0 |
| confirmation | 3um | 5 | 6.0 | 5.5 | 1.0 | +5.0 [+1.0, +10.0] | 0.25 | 0.05 | +0.20 [+0.05, +0.39] | 40.0 |
| confirmation | 3um | 10 | 6.0 | 6.0 | 1.0 | +5.0 [+1.5, +8.9] | 0.35 | 0.10 | +0.25 [+0.08, +0.43] | 80.0 |
| confirmation | 3um | 20 | 4.2 | 4.2 | 1.0 | +3.3 [+1.6, +5.2] | 0.55 | 0.18 | +0.37 [+0.20, +0.53] | 50.0 |
| confirmation | 3um | 50 | 2.4 | 2.4 | 1.0 | +1.4 [+0.7, +2.2] | 0.75 | 0.42 | +0.33 [+0.17, +0.51] | 30.0 |

Every arm, pooled over maps. Each cell is precision with the rarity list / with random K (%).

| Seeds | Arm | K = 5 | K = 10 | K = 20 | K = 50 |
|---|---|---:|---:|---:|---:|
| benchmark | GP, no QC | 38.3 / 9.1 | 37.2 / 9.1 | 35.3 / 9.1 | 28.5 / 9.1 |
| benchmark | GP + previous QC | 33.7 / 8.8 | 36.0 / 8.8 | 31.2 / 8.8 | 21.6 / 8.8 |
| benchmark | GP + drift-aware QC | 27.0 / 8.1 | 29.5 / 8.1 | 25.8 / 8.1 | 19.3 / 8.1 |
| benchmark | Maximin + drift-aware QC | 12.3 / 0.8 | 8.5 / 0.8 | 6.6 / 0.8 | 2.9 / 0.8 |
| confirmation | Published GP + QC | 36.7 / 10.3 | 38.0 / 10.3 | 34.2 / 10.3 | 25.1 / 10.3 |
| confirmation | GP, no QC | 37.7 / 10.7 | 41.8 / 10.7 | 40.4 / 10.7 | 32.8 / 10.7 |
| confirmation | Rejections spend the bonus | 31.3 / 8.7 | 33.5 / 8.7 | 29.7 / 8.7 | 22.8 / 8.7 |
| confirmation | Amplitude-free QC | 44.3 / 12.0 | 47.0 / 12.0 | 41.7 / 12.0 | 31.6 / 12.0 |
| confirmation | Amplitude-free QC + spent rejections | 41.0 / 10.5 | 41.5 / 10.5 | 37.8 / 10.5 | 28.9 / 10.5 |

Across all arms, scenarios and budgets, the pooled interval against random K is above zero in 180 of 180 cells for precision and 180 of 180 for regions. With ties broken at random it is 180 of 180 for precision. By map it is 532 of 540 for precision and 528 of 540 for regions. These intervals are not adjusted for the number of cells.

The 20 map cells whose interval reaches zero are inconclusive, with mean differences from +0.0006 up. They are `gp_revised_qc` on 1d3um (1), `maximin` on 1d7um (16), `amplitude_free` on 3um (1), `amplitude_free` on 1d3um (1), `amplitude_free_spend` on 3um (1).

Precision divides by min(K, accepted readings) on both sides. Fewer than K accepted readings occur only at K = 50, on the 1d7um map, for `gp_revised_qc`, `maximin`. There the list holds every accepted reading and the comparison with random K is zero by definition.

## Net utility · mixed faults

Utility is distinct regions found minus cost times nominations. It uses region counts, so an alert has one price on every map. Fractions would make a region worth 3.5 times more on the two-region map than on the seven-region map. The price of counts is that maps with more regions weigh more in the pooled mean. Each threshold is chosen on two maps and scored on the third (`chosen_thresholds.csv`, `utility_means.csv`, `utility_paired.csv`). Sending no alert scores 0.

| Seeds | Cost | Thresholds for 1d3um, 1d7um, 3um | Tuned | Fixed 0.90 | Nominate all | Tuned − 0.90 | Tuned − all |
|---|---:|---|---:|---:|---:|---:|---:|
| benchmark | 0 | 0.85, 0.85, 0.85 | 1.62 | 1.58 | 1.62 | +0.03 [+0.00, +0.08] | +0.00 [+0.00, +0.00] |
| benchmark | 0.0003 | 0.85, 0.85, 0.85 | 1.60 | 1.57 | 1.57 | +0.03 [-0.00, +0.08] | +0.02 [+0.02, +0.02] |
| benchmark | 0.001 | 0.85, 0.85, 0.85 | 1.55 | 1.53 | 1.47 | +0.02 [-0.01, +0.07] | +0.08 [+0.08, +0.08] |
| benchmark | 0.003 | 0.85, 0.90, 0.90 | 1.40 | 1.42 | 1.17 | -0.01 [-0.02, -0.01] | +0.23 [+0.18, +0.27] |
| benchmark | 0.01 | 0.90, 0.99, 0.90 | 0.29 | 1.03 | 0.13 | -0.75 [-0.88, -0.62] | +0.15 [-0.00, +0.30] |
| benchmark | 0.03 | 0.90, 1.00, 0.95 | -0.56 | -0.07 | -2.84 | -0.49 [-0.61, -0.37] | +2.28 [+2.12, +2.44] |
| benchmark | 0.1 | 1.00, 1.00, 1.00 | -0.04 | -3.92 | -13.24 | +3.88 [+3.56, +4.20] | +13.21 [+12.80, +13.59] |
| confirmation | 0 | 0.85, 0.90, 0.85 | 1.53 | 1.53 | 1.55 | +0.00 [+0.00, +0.00] | -0.02 [-0.05, +0.00] |
| confirmation | 0.0003 | 0.85, 0.90, 0.85 | 1.51 | 1.52 | 1.51 | -0.00 [-0.00, -0.00] | +0.01 [-0.03, +0.03] |
| confirmation | 0.001 | 0.85, 0.90, 0.85 | 1.47 | 1.48 | 1.40 | -0.01 [-0.01, -0.01] | +0.07 [+0.03, +0.08] |
| confirmation | 0.003 | 0.90, 0.90, 0.90 | 1.37 | 1.37 | 1.11 | +0.00 [+0.00, +0.00] | +0.26 [+0.22, +0.28] |
| confirmation | 0.01 | 0.90, 0.99, 0.90 | 0.24 | 0.98 | 0.08 | -0.73 [-0.92, -0.55] | +0.16 [-0.03, +0.36] |
| confirmation | 0.03 | 0.90, 1.00, 1.00 | -0.45 | -0.14 | -2.86 | -0.31 [-0.55, -0.10] | +2.41 [+2.16, +2.65] |
| confirmation | 0.1 | 1.00, 1.00, 1.00 | -0.22 | -4.04 | -13.15 | +3.82 [+3.45, +4.15] | +12.93 [+12.36, +13.44] |

Tuned minus fixed 0.90 by held-out map:

| Seeds | Cost | 1d3um | 1d7um | 3um |
|---|---:|---:|---:|---:|
| benchmark | 0 | +0.00 [+0.00, +0.00] | +0.05 [+0.00, +0.15] | +0.05 [+0.00, +0.15] |
| benchmark | 0.0003 | -0.00 [-0.00, -0.00] | +0.05 [-0.00, +0.15] | +0.05 [-0.00, +0.15] |
| benchmark | 0.001 | -0.01 [-0.02, -0.01] | +0.04 [-0.01, +0.14] | +0.04 [-0.01, +0.14] |
| benchmark | 0.003 | -0.04 [-0.05, -0.04] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| benchmark | 0.01 | +0.00 [+0.00, +0.00] | -2.24 [-2.61, -1.85] | +0.00 [+0.00, +0.00] |
| benchmark | 0.03 | +0.00 [+0.00, +0.00] | -1.87 [-2.17, -1.56] | +0.39 [+0.19, +0.56] |
| benchmark | 0.1 | +5.69 [+4.97, +6.34] | -0.05 [-0.35, +0.27] | +6.00 [+5.36, +6.60] |
| confirmation | 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| confirmation | 0.0003 | -0.00 [-0.00, -0.00] | +0.00 [+0.00, +0.00] | -0.00 [-0.00, -0.00] |
| confirmation | 0.001 | -0.01 [-0.02, -0.01] | +0.00 [+0.00, +0.00] | -0.01 [-0.01, -0.01] |
| confirmation | 0.003 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| confirmation | 0.01 | +0.00 [+0.00, +0.00] | -2.20 [-2.78, -1.62] | +0.00 [+0.00, +0.00] |
| confirmation | 0.03 | +0.00 [+0.00, +0.00] | -1.74 [-2.33, -1.16] | +0.81 [+0.49, +1.13] |
| confirmation | 0.1 | +6.50 [+5.98, +6.97] | +0.05 [-0.54, +0.64] | +4.92 [+4.15, +5.66] |

## Limits

- Intervals are 95% bootstraps over seeds shared across maps. They describe new seeds on these three recordings and are **not evidence of generalisation to new samples**. They also treat each tuned threshold as fixed, so they leave out the uncertainty of choosing it from two maps.
- The rarity score and the reference regions both derive from loop opening. Beating random shows that the score recovers this operational target on a held-out map, not that it finds new material behaviour.
- The baseline draws from the readings that each policy acquired. It tests the final ranking, not the acquisition, and every arm except maximin had already steered its calls towards high rarity.
- The tuned threshold is not fully blind to the held-out map. The rarity models of the other two maps were fitted with that map among their development data.
- Thresholds are tuned within one fault scenario, as if the fault mix were known.
- The costs are illustrative. No reviewer time was measured. All five scenarios are in the CSV files.
