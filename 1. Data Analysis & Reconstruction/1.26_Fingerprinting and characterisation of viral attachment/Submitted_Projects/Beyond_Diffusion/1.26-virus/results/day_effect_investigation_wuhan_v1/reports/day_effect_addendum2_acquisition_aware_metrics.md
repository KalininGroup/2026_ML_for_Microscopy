# Addendum 2: acquisition-aware repeatability and separation metrics for all 330 models

Task 9 of the day-effect investigation. Companion to `day_effect_investigation_report.md` and `day_effect_addendum_roi_contrast.md`.

**What was done.** The acquisition setting recovered in Task 8 was joined onto every saved partition, and condition-specific distances were recomputed under three matching regimes, together with between-condition distances at comparable settings and a per-model acquisition-sensitivity measure. 330 models (168 global + 162 multi-state), 12,870 comparison rows, 5.4 min.

**Nothing was refitted.** Descriptors are unchanged, no batch correction was applied, and no movie was excluded from any dataset — restrictions exist only inside the comparison definitions in `run/d9_acquisition_join.py`.

---

## 1. Conventions, and two things stated carefully

**The acquisition setting is keyed on the recorded frame interval, which is exact metadata.** The field-of-view extent attached to each setting is **inferred** from the spread of detections (Task 8) and has *not* been independently verified against microscope records. It is reported as an inferred extent throughout and never used as a calibration.

| code | frame interval | frames | inferred extent | movies |
|---|---|---|---|---|
| **S20** | ≈20.0 ms | 2993 | ≈128.9 µm | 153 |
| **S24** | ≈23.9 ms | 2508 | ≈141.7 µm | 110 |
| **S33** | 33.1 ms | 1809 | ≈196.5 µm | 11 |
| **S50** | 49.8 ms (50 ms exposure) | 1198 | ≈128.9 µm | 1 |

**A comparison whose two sides share no acquisition setting is labelled `fully_confounded_with_setting`, and is *not* described as an acquisition effect.** In such a comparison day and setting are inseparable; either, both, or neither may be responsible. This corrects the phrasing I used in the previous addendum, where I called the Omicron D1/D2 comparison "a pure acquisition-setting comparison". It is not — it is an *inseparable* comparison.

**Movie-level and well-level aggregation are kept in separate columns everywhere** and are never averaged together. Unavailable quantities are `NaN`, never zero: 984 of 3,960 D1-vs-D2 rows and 1,980 of 6,930 between-condition rows are flagged `sufficient_support = False` and carry NaN rather than a fabricated zero.

Where the two sides of a comparison **share wells** — as the within-D1 acquisition contrast does — the well-level measures are undefined, because the well is not a unit that separates the groups. Those columns are NaN and flagged `well_level_defined = False`. (In the first run they computed as exactly 0.0, which would have read as "perfect well-level agreement"; that was wrong and is fixed.)

---

## 2. Per-condition D1 vs D2 under three regimes

Median over all 330 models, sufficient-support rows only. Movie level and well level reported separately.

### Absolute distances (movie level)

| condition | all movies | common setting | common setting + inoculum + window |
|---|---|---|---|
| Calu-3 NL63 active | 0.3493 | 0.2933 | 0.2903 |
| **Calu-3 NL63 inactive** | **0.3020** | **0.3020** | 0.2841 |
| Calu-3 Omicron BA.1 | 0.3871 | **n/a** | **n/a** |
| Calu-3 Wuhan | 0.2976 | 0.2917 | 0.2917 |

### Ratio to the within-well movie reference

| condition | all movies | common setting | common setting + inoculum + window |
|---|---|---|---|
| Calu-3 NL63 active | 1.2994 | 1.4058 | 1.5651 |
| **Calu-3 NL63 inactive** | **1.0187** | **1.0187** | **1.0335** |
| Calu-3 Omicron BA.1 | 1.3643 | **n/a** | **n/a** |
| Calu-3 Wuhan | 1.1416 | 1.1565 | 1.1565 |

### Well-level centroid distance (separate aggregation)

| condition | all movies | common setting | common setting + inoculum + window |
|---|---|---|---|
| Calu-3 NL63 active | 0.2557 | 0.1074 | 0.1371 |
| Calu-3 NL63 inactive | 0.0771 | 0.0771 | 0.1175 |
| Calu-3 Omicron BA.1 | 0.2656 | n/a | n/a |
| Calu-3 Wuhan | 0.1565 | 0.2203 | 0.2203 |

### Support

| condition | regime | models fully confounded | models with insufficient support | median movies D1 / D2 |
|---|---|---|---|---|
| NL63 active | all | 0 | 0 | 22 / 24 |
| NL63 active | common setting | 0 | **162** | 22 / 3 |
| NL63 active | +inoculum+window | 0 | 162 | 9 / 3 |
| NL63 inactive | all | 0 | 0 | 24 / 24 |
| NL63 inactive | common setting | 0 | 0 | 24 / 24 |
| NL63 inactive | +inoculum+window | 0 | 0 | 10 / 20 |
| **Omicron** | all | **330** | 0 | 23 / 24 |
| **Omicron** | common setting | — | **330** | **0 / 0** |
| Wuhan | all | 0 | 0 | 20 / 24 |
| Wuhan | common setting | 0 | 0 | 9 / 24 |

**Readings.**

- **NL63-inactive is the only condition whose D1-vs-D2 comparison is both fully setting-matched and fully supported.** Its ratio is **1.019** — the between-day distance is indistinguishable from the movie-to-movie variation inside one well. This is the cleanest repeatability number in the dataset, and it is reassuringly close to 1.
- **Omicron cannot be evaluated at a matched setting at all.** All 330 models are flagged fully confounded under `all_movies`, and the matched regime has zero movies on both sides. Its apparently poor repeatability (ratio 1.364, the worst of the four) is uninterpretable — not evidence of an acquisition effect, and not evidence of biological irreproducibility either.
- **NL63-active gets *worse* under matching, not better** (1.299 → 1.406 → 1.565). This is a selection effect, not a reduction: the matched regime leaves only 3 D2 movies, and all 162 multi-state models fall below the support threshold. The matched number is based on a much smaller and less representative subset, which is exactly the distinction the brief asked to preserve.
- **Wuhan is essentially unchanged by matching** (1.142 → 1.157), consistent with the within-D1 contrast in Addendum 1 showing that the setting does not drive composition.

---

## 3. The three focus comparisons

Median over models, all 330 with sufficient support.

| comparison | movies A / B | trajectories A / B | movie-level JS | within-well reference | ratio | well-level centroid |
|---|---|---|---|---|---|---|
| **NL63-inactive W4 D1 vs W4 D2** | 10 / 10 | 1,677 / 1,663 | 0.2908 | 0.2632 | **1.0122** | 0.1204 |
| **Wuhan W1+W2 at S24, D1 vs D2** | 9 / 24 | 2,507 / 8,001 | 0.2917 | 0.2571 | 1.1565 | 0.2203 |
| **Wuhan vs Omicron within D1 at S24** | 9 / 23 | 2,535 / 6,137 | 0.2294 | — | 0.971 | 0.1027 |

- The **W4 D1-vs-D2 well pair** is the single tightest comparison available: same condition, same inoculum, same acquisition window, same setting, ten movies each side, ratio **1.012**. Day-to-day reproducibility at this level of control is essentially perfect at the resolution these metrics can see.
- **Wuhan W1+W2 at the shared S24 setting** still shows a ratio of 1.157. The residual is small but consistent, and it is not an acquisition artefact — both sides are at the same setting.
- **Wuhan versus Omicron within D1 at S24** gives a median ratio of **0.971** — the virus contrast is *smaller* than the within-well movie spread. This is a sobering number for the biological ambition of the project and is discussed in §5.

---

## 4. Acquisition sensitivity across all models

Within-D1 Wuhan, setting S33 versus S24, which is the only place in the dataset where the setting changes with day, well, cells and virus held fixed.

| analysis | scope | models | movie-level JS | within-well reference | ratio |
|---|---|---|---|---|---|
| global | Calu3_D1_W1 | 168 | 0.1673 | 0.1610 | 1.029 |
| global | Calu3_D1_W2 | 168 | 0.2163 | 0.1992 | 1.076 |
| global | pooled W1+W2 | 168 | 0.1946 | 0.1783 | **1.049** |
| multi-state | Calu3_D1_W1 | 162 | 0.2446 | 0.2451 | 1.005 |
| multi-state | Calu3_D1_W2 | 162 | 0.4120 | 0.3937 | 1.037 |
| multi-state | pooled W1+W2 | 162 | 0.3291 | 0.3190 | **1.033** |

All 990 comparisons have sufficient support. The median ratio across all models is **1.046** (IQR 1.003–1.083, full range 0.817–1.306). **Changing the acquisition setting moves the cluster composition by about 5% more than swapping one movie for another** — confirming, now across all 330 models rather than two references, the Task 7 result that the setting is a tracking-quality factor rather than a composition factor.

The per-model spread is nonetheless usable as a selection axis: the least sensitive models sit at ratio ≈ 1.000 (`F2+F3__kmeans__k4`, `F1__hdbscan__mcs386_ms25`, `F1__gmm__k3`), the most sensitive above 1.30.

---

## 5. Between-condition distances at comparable settings

Median over models, restricted to the settings the two conditions share. Sorted by ratio to the within-well reference.

| condition pair | shared | movies | JS | within-well | **ratio** | well centroid |
|---|---|---|---|---|---|---|
| Calu-3 NL63-act vs LLC NL63-inact | S20 | 21 / 24 | 0.3672 | 0.2811 | **1.314** | 0.2522 |
| Calu-3 NL63-act vs LLC NL63-act | S20 | 21 / 23 | 0.3542 | 0.2549 | **1.273** | 0.2162 |
| LLC NL63-inact vs LLC Wuhan | S20 | 24 / 41 | 0.3933 | 0.3111 | 1.234 | 0.1908 |
| Calu-3 NL63-act vs Calu-3 Wuhan | S24 | 25 / 33 | 0.3376 | 0.2573 | 1.230 | 0.1684 |
| LLC NL63-act vs LLC Wuhan | S20 | 23 / 41 | 0.3822 | 0.3017 | 1.228 | 0.1314 |
| Calu-3 NL63-act vs LLC Wuhan | S20 | 21 / 41 | 0.3508 | 0.2894 | 1.215 | 0.1965 |
| Calu-3 NL63-act vs Calu-3 Omicron | S20+S24 | 46 / 47 | 0.3278 | 0.2707 | 1.188 | 0.0822 |
| Calu-3 Omicron vs LLC NL63-inact | S20 | 24 / 24 | 0.3695 | 0.3144 | 1.175 | 0.2200 |
| Calu-3 Omicron vs LLC NL63-act | S20 | 24 / 23 | 0.3587 | 0.2927 | 1.169 | 0.2014 |
| Calu-3 Omicron vs LLC Wuhan | S20 | 24 / 41 | 0.3576 | 0.3122 | 1.166 | 0.1722 |
| **Calu-3 Omicron vs Calu-3 Wuhan** | S24 | 23 / 33 | 0.2733 | 0.2544 | **1.086** | 0.1027 |
| **Calu-3 NL63-act vs NL63-inact** | S24 | 25 / 48 | 0.3084 | 0.2828 | **1.082** | 0.1372 |
| Calu-3 NL63-inact vs Calu-3 Omicron | S24 | 48 / 23 | 0.3014 | 0.2811 | 1.074 | 0.1564 |
| Calu-3 NL63-inact vs Calu-3 Wuhan | S24 | 48 / 33 | 0.3236 | 0.2886 | 1.059 | 0.1477 |
| **LLC NL63-act vs NL63-inact** | S20 | 23 / 24 | 0.3047 | 0.2960 | **1.024** | 0.1179 |

### Six condition pairs share no acquisition setting and are flagged, not reported

| pair | models flagged |
|---|---|
| Calu-3 NL63-inactive vs LLC NL63-active | 330 |
| Calu-3 NL63-inactive vs LLC NL63-inactive | 330 |
| Calu-3 NL63-inactive vs LLC Wuhan | 330 |
| Calu-3 Wuhan vs LLC NL63-active | 330 |
| Calu-3 Wuhan vs LLC NL63-inactive | 330 |
| **Calu-3 Wuhan vs LLC Wuhan** | 330 |

The last of these is the project's headline cell-line contrast. **It cannot be made at a matched acquisition setting anywhere in the dataset** — Calu-3 Wuhan exists only at S24 and S33, LLC Wuhan only at S20. Any Calu-3-versus-LLC statement about Wuhan carries an inseparable mixture of cell line, session and acquisition setting.

**Readings.**

- The largest between-condition ratios are **cell-line** contrasts at the shared S20 setting (1.27–1.31). But Calu-3 at S20 exists only in the D2 NL63-active and Omicron wells, so these contrasts remain confounded with session, since LLC occupies a single session.
- The **virus** contrasts within one cell line and one setting are far weaker: Wuhan vs Omicron on Calu-3 at 1.086, NL63-active vs inactive on Calu-3 at 1.082 and on LLC at **1.024**.
- The NL63 active-versus-inactive contrast — the project's internal positive control, where a known difference in the particles exists — is the *weakest* of all 15 comparable pairs on LLC. That is a result worth taking seriously about the sensitivity of these fingerprints.

---

## 6. Which representations behave how

Median over global models:

| representation | clean repeatability (ratio, ↓) | acquisition sensitivity (→1) | virus separation (JS, ↑) | separation / repeatability (↑) |
|---|---|---|---|---|
| F1 | **0.983** | **1.005** | 0.157 | 0.602 |
| F3 | 1.021 | 1.050 | 0.198 | **0.734** |
| F2 | 1.028 | 1.069 | **0.208** | 0.724 |
| F1+F2 | 1.021 | 1.034 | 0.197 | 0.689 |
| F1+F3 | 1.030 | 1.045 | 0.205 | 0.724 |
| F2+F3 | 1.032 | 1.074 | 0.203 | 0.707 |
| F1+F2+F3 | 1.023 | 1.070 | 0.206 | 0.719 |

By algorithm: GMM 1.028 / 1.034 / 0.193, k-means 1.021 / 1.052 / 0.193, HDBSCAN 1.025 / 1.076 / **0.209**.

There is a visible trade-off. **F1 is the most reproducible and the least acquisition-sensitive, and also separates the viruses least.** F2 and F3 separate better but are more acquisition-sensitive. No representation escapes it, and the ratio axis (`separation / repeatability`) never exceeds 0.95 for any model — i.e. **for every one of the 330 models, the Wuhan-versus-Omicron separation is smaller than the NL63-inactive day-to-day repeatability distance.**

Illustrative models on each axis (global):

- **Least acquisition-sensitive**: `F2+F3__kmeans__k4` (1.0000), `F1__hdbscan__mcs386_ms25` (0.9997), `F1__gmm__k3` (1.0003)
- **Best clean repeatability ratio**: `F1+F2+F3__kmeans__k2` (0.927), `F2+F3__gmm__k2` (0.929), `F1__gmm__k2` (0.931)
- **Best separation per unit repeatability**: `F3__gmm__k3` (0.947), `F3__hdbscan__mcs381_ms25` (0.860), `F3__hdbscan__mcs76_ms25` (0.853)

Multi-state models show the same ordering with uniformly larger distances (clean repeatability JS 0.40–0.47 against 0.27–0.29 globally), as expected from their much smaller populations. The targeted temporal representation **T** is the least acquisition-sensitive multi-state representation (0.999).

---

## 7. Consolidated export

`tables/ALL_MODELS_with_acquisition_metrics.csv` — **330 models × 343 columns**. It is the existing `ALL_MODELS_comparison` table plus:

- `D1D2__<condition>__<regime>__*` — 4 conditions × 3 regimes × 12 measures
- `FOCUS__NL63inactive_W4_D1_vs_D2__*`, `FOCUS__Wuhan_W1W2_S24_D1_vs_D2__*`
- `BETWEEN__Wuhan_vs_Omicron_withinD1_S24__*`
- `ACQSENS__{Calu3_D1_W1, Calu3_D1_W2, pooled_W1_W2}__*`

Each block carries both aggregation levels separately (`js_movie_between`, `js_movie_within_well`, `ratio_movie_between_over_within`; `js_well_between`, `js_well_centroid`, `ratio_well_between_over_within`), the counts (`n_movies_A/B`, `n_traj_A/B`), and the two flags (`sufficient_support`, `fully_confounded_with_setting`). All-NaN columns are retained explicitly so a downstream script sees an empty column rather than a missing one.

Eight ready-made Pareto axes:

| column | meaning | direction |
|---|---|---|
| `pareto_clean_repeatability_js` | D1 vs D2 on NL63-inactive, fully matched | lower better |
| `pareto_clean_repeatability_ratio` | the same over the within-well reference | lower better |
| `pareto_acquisition_sensitivity_ratio` | within-D1 Wuhan S33 vs S24 over within-well | closer to 1 |
| `pareto_virus_separation_js` | Wuhan vs Omicron within D1 at S24 | higher better |
| `pareto_virus_separation_ratio` | the same over the within-well reference | higher better |
| `pareto_virus_separation_over_repeat` | separation ÷ clean repeatability | higher better |
| `pareto_wuhan_S24_repeatability_js` | Wuhan W1+W2 at S24, D1 vs D2 | lower better |
| `pareto_nl63inact_W4_repeatability_js` | the W4 well pair | lower better |

All eight are populated for all 330 models.

Long-format tables: `t9_acquisition_aware_distances.csv` (12,870 rows), `t9_acquisition_sensitivity_by_model.csv` (990 rows), `t9_support_summary.csv`.

---

## 8. Interpretation

**Confirmed.** NL63-inactive is a clean, fully-matched D1/D2 comparison and its repeatability ratio is 1.019 — effectively perfect at this resolution. The acquisition setting shifts cluster composition by only ~5% more than swapping one movie, across all 330 models. Six condition pairs, including Calu-3 Wuhan versus LLC Wuhan, share no acquisition setting and cannot be compared at matched settings.

**Plausible.** The residual Wuhan D1/D2 ratio of 1.157 at a matched setting reflects something about the biological preparation rather than acquisition. Nothing identifies what, and the effect is small.

**Unresolved, and the most consequential thing here.** For every one of the 330 models, the Wuhan-versus-Omicron separation at a matched setting is *smaller* than the NL63-inactive day-to-day repeatability distance (ratio axis max 0.947), and the NL63 active-versus-inactive contrast — the internal positive control — is the weakest comparable pair on LLC at 1.024. Taken at face value this says the fingerprints currently resolve experimental variation better than they resolve the biology they were built for.

I would not conclude from this that the biology is absent. The metrics here are prevalence distances over cluster labels, which discard within-cluster structure, and the contrasts are measured on movie-level profiles where the movie-to-movie spread is large. But I also would not want the Pareto analysis to proceed without this on the table, because a model chosen to maximise biological separation under these metrics is currently choosing among differences smaller than the measurement's own noise floor.

**Recommended framing for the Pareto step.** Use `pareto_clean_repeatability_ratio` (NL63-inactive, the only trustworthy repeatability axis) and `pareto_acquisition_sensitivity_ratio` as constraints, and treat `pareto_virus_separation_*` as exploratory rather than as an objective to maximise — with the caveat above attached to any model selected on it.

---

## 9. What was not done

No model refitted, no descriptor modified, no batch correction, no movie excluded. Stage 8 (extended features) and Stage 9 (stability/sensitivity) of the main analysis remain unstarted and unauthorised.

Code: `fingerprint/run/d9_acquisition_join.py` (`--export-only` re-exports from saved distances without recomputation), `fingerprint/tools/d9_summary.py`.

The analysis stops here for review.
