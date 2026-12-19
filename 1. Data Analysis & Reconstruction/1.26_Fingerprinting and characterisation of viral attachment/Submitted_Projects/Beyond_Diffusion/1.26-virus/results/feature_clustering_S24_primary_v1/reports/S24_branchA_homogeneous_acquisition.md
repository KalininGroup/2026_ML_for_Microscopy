# Branch A — Viral motion fingerprinting under homogeneous acquisition (S24)

Output directory: `cleaned_data/feature_clustering_S24_primary_v1/`
Companion explorer: `notebooks/viral_fingerprint_S24_results_explorer.ipynb`

This report covers requests A1–A7 of the revised specification. It describes
what was done, the numbers that were produced, and — equally important — the
comparisons that are *structurally unavailable* inside S24 and are therefore
reported as missing rather than as zero.

---

## A1. Verification of the S24 population

The six figures of the proposed primary population were re-derived from the
cleaned dataset by `run/s0_population.py` and matched the inventory exactly:

| quantity | verified value |
|---|---|
| retained trajectories | **29,916** |
| movies | **129** |
| wells | **13** |
| biological conditions | **4** |
| multi-state trajectories | **5,347** (17.87 %) |
| minimum representation completeness | **0.986496** (≥ 0.9865) |

Composition:

| split | groups |
|---|---|
| session | 240305_Calu3_D1 — 78 movies, 8 wells, 16,837 traj; 240313_Calu3_D2 — 51 movies, 5 wells, 13,079 traj |
| window | t0 — 105 movies, 12 wells, 24,742 traj; 30 min — 24 movies, 6 wells, 5,174 traj |
| condition | Wuhan 10,539; Omicron 6,137; NL63-inactive 8,604; NL63-active 4,636 |

Feature completeness per representation: F1, F2 and F1+F2 are complete
(1.0000). Every representation containing F3 is 0.986496 complete; the 404
ineligible trajectories are all lost to a single descriptor,
`half_mobility_change_normalized`.

S20 and S33 were held completely outside preprocessing, scaling, PCA and
clustering. No original or cleaned file was modified; the S24 feature tables
are a subset materialised into
`feature_clustering_S24_primary_v1/features/`.

## A2. Descriptors and preprocessing

Trajectory-level feature **extraction was not repeated** and descriptor
definitions were **not modified**. The existing F1 (6 physical), F2 (7
state-based), F3 (5 primary temporal) descriptors and the supplementary T and
T+F2 multi-state sets were reused verbatim.

Every data-dependent preprocessing parameter — winsorisation limits,
transforms, scaler centres and scales, the correlation-based redundancy plan
and the PCA basis — was refitted **exclusively on the 29,916 S24
trajectories**. The fitted objects are saved under `preprocessing/` and
`pca/` for future projection of held-out data (S20, S33).

Refitting redundancy reduction on S24 reproduced the full-dataset decisions
exactly, which is a useful robustness observation:

| combination | removed on S24 | removed on the full dataset |
|---|---|---|
| F2, F2+F3 | `occupancy_entropy` | same |
| F1+F2, F1+F2+F3 | `occupancy_entropy`; `global_D_dcmss_gap_aware_time_weighted_mean` | same |
| F1, F3, F1+F3 | none | none |

## A3. PCA and the clustering grid

PCA at the 90 % variance target, refitted on S24:

| representation | input features | components (S24) | components (full) | PC1 variance (S24) |
|---|---|---|---|---|
| F1 | 6 | 3 | 3 | 0.704 |
| F2 | 6 | 3 | 3 | 0.551 |
| F3 | 11 | 6 | 6 | 0.290 |
| F1+F2 | 11 | **5** | 4 | 0.586 |
| F1+F3 | 17 | **8** | 7 | 0.450 |
| F2+F3 | 17 | 6 | 6 | 0.397 |
| F1+F2+F3 | 22 | 7 | 7 | 0.466 |

S24 is marginally *less* compressible than the full dataset in two
combinations (one extra component each). Consistent with the position taken
earlier in the project, limited compressibility is not interpreted as noise.

The clustering grid was repeated without methodological change: K-means
k = 2–10, GMM k = 2–10, HDBSCAN over the original *relative* `min_cluster_size`
fractions (0.001, 0.005, 0.010) with the absolute sizes recalculated for
n = 29,916, and `min_samples` ∈ {10, 25}.

**330 models** were fitted in total (identical grid size to the full-dataset
family):

| analysis | K-means | GMM | HDBSCAN |
|---|---|---|---|
| global | 63 | 63 | 42 |
| multi-state | 81 | 63 | 18 |

Fitted preprocessing, PCA and clustering objects are all persisted.

## A4. Multi-state analysis

The multi-state analysis was repeated on the **5,347** multi-state S24
trajectories, including the supplementary T and T+F2 representations
(9 models each). It was *not* restricted to within-state clustering or to
fixed-duration trajectories. 162 multi-state models were fitted and all 162
received the biological evaluation.

Multi-state prevalence under homogeneous acquisition differs markedly between
conditions:

| condition | trajectories | multi-state | % |
|---|---|---|---|
| Wuhan | 10,539 | 2,831 | **26.86** |
| Omicron | 6,137 | 1,137 | **18.53** |
| NL63 inactive | 8,604 | 950 | 11.04 |
| NL63 active | 4,636 | 429 | 9.25 |

This ordering must still be read with care: multi-state prevalence also
differs between the two sessions (D1 14.54 %, D2 22.17 %), and the condition
margins are not balanced across sessions.

## A5. Mathematical metrics

All metrics from the original analysis were produced for every configuration.
No model was rejected for low prevalence and none was selected by maximising
silhouette.

| | S24 | full dataset |
|---|---|---|
| median silhouette, K-means | 0.352 | 0.380 |
| median silhouette, GMM | 0.327 | 0.341 |
| median silhouette, HDBSCAN | 0.438 | 0.465 |
| strong_candidate / retain / borderline / low_priority | 78 / 163 / 68 / 21 | 78 / 160 / 70 / 22 |

HDBSCAN noise fraction on S24: median 0.072 (global, range 0.028–0.379) and
0.147 (multi-state, range 0.001–0.301). Noise is retained as an explicit
category throughout and is never treated as a phenotype.

The highest silhouettes on S24 are, as before, the coarse low-k partitions
(`F1__hdbscan__mcs299_ms25`, k = 2, silhouette 0.737; `F2__kmeans__k4`,
0.714). These are *not* treated as the best models.

## A6. Aggregate biological evaluation

The original aggregate evaluation was retained. Equal-well, equal-movie and
trajectory-weighted summaries are stored separately; for the multi-state
models both conditional and unconditional prevalence are reported.

### D1–D2 repeatability by condition (equal-well weighting, 168 global models)

| condition | wells D1 / D2 | median D1–D2 centroid distance | median ratio cross/within | fraction of models with ratio > 1 | full-dataset distance |
|---|---|---|---|---|---|
| NL63 inactive | 2 / 2 | **0.0713** | **0.969** | 0.357 | 0.0760 |
| NL63 active | 2 / **1** | 0.1037 | 1.167 | 0.816 | 0.2798 |
| Wuhan | 2 / 2 | **0.2094** | **2.044** | **1.000** | 0.1735 |
| Omicron | — | **unavailable** | **unavailable** | — | 0.3057 |

Three points matter here.

1. **NL63-inactive is the clean, well-replicated, acquisition-matched case,
   and it is repeatable**: the cross-session distance is indistinguishable
   from the within-session distance (ratio 0.97), and it was already so on
   the full dataset.
2. **The Wuhan D1–D2 difference is not explained by acquisition setting.**
   Restricting to a single acquisition setting made it *larger*, not smaller
   (0.174 → 0.209), and the cross-session distance exceeds the within-session
   distance in **100 % of the 168 models**. Within S24 the Wuhan D1 side is
   supported by 9 movies against 24 on D2, so part of this is reduced
   sampling, but the direction is unambiguous and consistent.
3. **NL63-active appears much more repeatable on S24 (0.280 → 0.104), but the
   D2 side is a single well with 3 movies and 262 trajectories.** This is a
   limited-support comparison and the improvement must not be read as
   evidence that acquisition was the cause.

**Omicron D1–D2 repeatability is unavailable within S24 and is reported as
missing.** Omicron on D2 was acquired only at S20; it has no S24 counterpart.
It is never scored as zero variability.

### Between-condition separation on D1

All six within-Calu-3 condition pairs are available on D1 with two wells per
side. On D2 only three pairs are available, and the NL63-active side has a
single well. `biological/available_contrasts.csv` lists them exactly.

Aggregate separation ratios are lower on S24 than on the full dataset
(median `R_overall` 1.254 vs 1.482 for K-means). That is expected and is
**not** evidence that S24 is worse: the full-dataset ratio is inflated by the
Calu-3-versus-LLC-MK2 contrast, which is removed by construction from S24 and
which is itself almost perfectly confounded with acquisition setting.

Well-level and movie-level variability are kept in separate columns
throughout and are never pooled.

## A7. Outputs

Everything is written under `feature_clustering_S24_primary_v1/`:
`preprocessing/`, `pca/`, `clustering/`, `multistate/`, `biological/`,
`baseline/`, `figures/`, `interpretation/`, `tables/`, `logs/`,
`phenotype_discovery/`.

`clustering/ALL_MODELS_comparison.csv` is the consolidated sortable table
(330 models × 119 columns), with figure and table paths resolved per model.
Figures were generated for **all 351 figure sets** rather than only for a
mathematically selected subset. Numerical results exist for every model, so
further plots can be generated on demand.

### A pre-existing bug found and fixed

The five DC-MSS **baseline** figure sets had been failing silently in stage 6
of *both* runs with `ValueError: invalid literal for int() with base 10:
'confined'` — `vfpfull/figs.py::cluster_order` assumed integer cluster labels,
which does not hold for the named DC-MSS categories. This was a pre-existing
defect, not one introduced by the S24 run. It is fixed (alphabetical fallback
for non-numeric categories) and `run/f6b_baseline_figures.py` regenerated 5/5
baseline figure sets for both populations. Only figures were affected; the
baseline CSVs had already been written.

---

## Limitations carried into the interpretation

- Within S24, cell line is fixed to Calu-3 by construction. No cell-line
  comparison exists in this family.
- Omicron has no D2 representation; day reproducibility for every contrast
  involving Omicron is structurally unavailable.
- NL63-active D2 rests on one well (3 movies, 262 trajectories).
- Recorded inoculum volume is retained as metadata only. It was not used to
  exclude, stratify or correct anything, and it is not interpreted as a known
  viral concentration.
- Acquisition field-of-view extent is **inferred** from the spread of
  detections and has not been verified against camera metadata. Only the
  nominal frame interval is exact metadata.
