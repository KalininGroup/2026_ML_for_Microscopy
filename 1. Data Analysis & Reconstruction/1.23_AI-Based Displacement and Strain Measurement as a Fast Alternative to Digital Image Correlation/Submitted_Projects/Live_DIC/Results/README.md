# S1 CPU optimization results

## Direct comparison

![Before and after](paired.png)

| Input | Previous median | Optimized median | Reduction |
|---|---:|---:|---:|
| BMP 2048 × 1536 | 1323.6 ms | 809.0 ms | 38.9% |
| TIFF 3072 × 2304 | 5661.8 ms | 2818.7 ms | 50.2% |
| Simulated 2048 × 1536 | 1417.4 ms | 838.9 ms | 40.8% |
| Simulated 512 × 512 | 127.1 ms | 88.5 ms | 30.3% |

The two implementations ran in alternating order on the same AMD Ryzen 5 5600X with four CPU threads. Each experimental pair was repeated six times. Each simulated size used six different known warps. The measurements cover direct registration through strain, excluding image loading, reference setup, quality scores, saving and display. All 24 timed comparisons and two warm-ups matched exactly, including missing-value locations, both displacement components, three strain components, principal strains, maximum shear and validity masks. This is a numerical regression result, not a guarantee of physical accuracy.

[Paired measurements](pairs.csv) include both warm-ups as rep −1. The first large TIFF pass fills 12 reference tiles and takes 3.90 s. It should be kept separate from steady-state times. The recorded 625.8 MiB tile reservation is an estimate, not peak memory. Larger scans exceeding the 640 MiB budget recompute uncached tiles. Incremental mode may keep multiple references. Numba compilation occurs at reference setup on first use and is excluded from solver timing.

## Implementation

- Cache reference normalization and local variances at all four window sizes. Reuse fixed-reference Q3 appearance features during live operation.
- Keep the original OpenCV interpolation and Sobel gradients. Share warp coordinates across the two context scales. Combine nine local products and sums in a parallel Numba kernel with reflected boundaries, retaining only sampled columns and returning statistics at the measurement lattice.
- Retain reference descriptors, halo context and statistics for each tiled reference independently. Each new anchor receives a separate cache. Weights, precision of model inputs, search range, masks and strain definition are unchanged.

See the [Python quick start](../README.md) and [CPU settings](../SEM_Live/SEM_LIVE.md).

## Repeated comparison with classical DIC

In the separate three-method run, the optimized CNN reached a median of 0.777 s for six simulated 2048 × 1536 frames, compared with 1.144 s for direct affine DIC and 1.364 s for the hybrid. The CNN had the lowest strain RMSE on those cases (0.0000459). Classical Lucas–Kanade initialization brought affine DIC to 0.752 s in the separate sensitivity run, with higher strain RMSE (0.0017191). This shows why initialization matters when comparing computation times.

For the supplied TIFF, the CNN and LK-initialized affine solver had similar median times (2.580 and 2.615 s). Mean displacement differences from Ncorr were 0.0899 and 0.0394 px respectively. The hybrid improved that agreement to 0.0290 px at 4.882 s. For the standard BMP, the CNN took 0.836 s versus 1.257 s for LK-initialized affine but disagreed more with Ncorr. The data support faster CNN inference with unchanged numerical results relative to the previous S1 implementation. They do not establish uniformly faster or more accurate results than a well-initialized classical solver.

Each table uses its own timed runs. Use the paired timings above for the effect of the implementation change and the following results for algorithm comparisons.

[Benchmark figure](three/benchmark.png) · [Stage timings](three/summary.csv) · [All 90 evaluations](three/runs.csv) · [Classical sensitivity results](three/control.csv)

Same experimental protocol as the previous three-way comparison with a circular radius of 10 grid intervals. The two affine methods share a 20 px subset radius except for the filtered BMP condition which uses radius 36 px for both. The CNN does not use a classical subset. The reduced time did not change pooled error or site counts in the 90 comparisons within numerical tolerance. The timing ranges reflect individual trials, not population confidence intervals. Short tests do not establish a universal speed advantage.

The experimental errors compare with Ncorr. The simulated errors use known motion on public Inconel texture. Strain RMSE pools Exx, Eyy and tensor Exy on shared gauges. Finite coverage alone does not establish accuracy. The BMP focus warning remains active.

## Three-way comparison

| Input | Method | Median ms | Range ms | EPE px | Strain RMSE | Finite gauge coverage |
|---|---|---:|---:|---:|---:|---:|
| BMP · standard | CNN | 836.4 | 825.9–842.8 | 1.17991 | 0.0039121 | 100.00% |
| BMP · standard | Hybrid | 2204.5 | 2159.0–2239.3 | 1.11286 | 0.0038712 | 100.00% |
| BMP · standard | Affine | 1391.7 | 1369.3–1473.9 | 3.97855 | 0.0051682 | 100.00% |
| BMP · filtered | CNN | 827.1 | 824.2–837.8 | 1.17991 | 0.0039121 | 100.00% |
| BMP · filtered | Hybrid | 2381.1 | 2365.1–2426.5 | 0.94207 | 0.0023953 | 100.00% |
| BMP · filtered | Affine | 1855.8 | 1823.4–1959.4 | 0.96692 | 0.0024547 | 100.00% |
| TIFF · standard | CNN | 2580.4 | 2558.2–2618.8 | 0.08988 | 0.0001976 | 100.00% |
| TIFF · standard | Hybrid | 4881.8 | 4843.2–4931.7 | 0.02900 | 0.0000737 | 100.00% |
| TIFF · standard | Affine | 3054.4 | 3014.0–3148.0 | 1.14473 | 0.0026738 | 100.00% |
| Simulated · ROI | CNN | 87.1 | 86.7–88.2 | 0.01271 | 0.0000551 | 96.28% |
| Simulated · ROI | Hybrid | 133.2 | 127.6–139.8 | 0.01734 | 0.0000840 | 96.25% |
| Simulated · ROI | Affine | 84.5 | 69.7–110.8 | 0.57764 | 0.0040822 | 96.52% |
| Simulated · full | CNN | 777.0 | 742.3–875.6 | 0.01038 | 0.0000459 | 98.99% |
| Simulated · full | Hybrid | 1363.5 | 1311.5–1466.6 | 0.01210 | 0.0000552 | 98.99% |
| Simulated · full | Affine | 1143.6 | 678.4–1334.2 | 1.09566 | 0.0030479 | 99.15% |

## Additional classical initialization check

A separate run uses pyramidal Lucas–Kanade at 16 px pitch, median consensus and interpolation to 10 px to seed the same affine solver. This is a sensitivity test for the choice of initial guess. It includes the cost of LK, uses three repeats per experimental condition and one evaluation per synthetic pair. It ran separately after the main study and uses its own valid intersection with the comparator.

| Input | Method | Median ms | Range ms | EPE px | Strain RMSE | Finite gauge coverage |
|---|---|---:|---:|---:|---:|---:|
| BMP · standard | LK + Affine | 1256.6 | 1255.5–1311.5 | 0.87634 | 0.0023042 | 100.00% |
| BMP · filtered | LK + Affine | 1726.7 | 1669.6–1734.7 | 0.93928 | 0.0023693 | 100.00% |
| TIFF · standard | LK + Affine | 2615.4 | 2584.5–2766.0 | 0.03943 | 0.0001159 | 100.00% |
| Simulated · ROI | LK + Affine | 68.6 | 64.5–81.5 | 0.01819 | 0.0000876 | 96.25% |
| Simulated · full | LK + Affine | 752.1 | 672.1–879.6 | 0.06609 | 0.0017191 | 99.03% |

## Live acquisition replay

These independent runs cover file arrival through delivery to a withdrawn desktop widget, including settling, Q3, image recognition, archiving and drawing. The reference was initialized before timing. The default square strain radius 2 is used here with hybrid turned off. This is separate from the solver benchmark at circular radius 10.

| Sequence | Earlier median | New median | New p95 | Longest file-to-widget | Delivered |
|---|---:|---:|---:|---:|---:|
| [full, 4 s interval](full/result.csv) | 2953 ms | 2131 ms | 2417 ms | 2423 ms | 7/7 |
| [roi, 1 s interval](roi/result.csv) | 730 ms | 734 ms | 783 ms | 805 ms | 12/12 |

The live runs matched the earlier sessions in frame state and event labels. Displacement, strain, flags, vector and strain confidence, accepted sites and detector agreement were also checked against the corresponding archived frames. A warning counts as delivery. Neither replay accumulated a backlog.

## Reproduce

See [reproduction instructions](../SEM_Live/REPRODUCE.md).
