# Homogeneous-acquisition dataset inventory

Preparatory task 2 of 2, requested before repeating the primary clustering analysis on a
single acquisition setting.

Script: `fingerprint/run/d11_inventory.py` · Module: `fingerprint/dayfx/wide.py`
Tables: `tables/` · Log: `logs/task11_inventory.txt`

This analysis is read-only with respect to data. No original or cleaned file was
modified, no trajectory was deleted, and **no clustering model was fitted or refitted**.
The output is a new directory of inventory tables; nothing elsewhere in the project was
touched.

**Setting terminology.** The acquisition setting is keyed on the recorded nominal frame
interval, which is exact metadata. The field-of-view extent attached to each setting is
**inferred** from the spread of detections (Addendum 2, Task 8) and has not been
independently verified against microscope records.

| setting | frame interval | frames | inferred extent |
|---|---|---|---|
| S20 | ~20.0 ms | 2993 | ~128.9 µm |
| **S24** | **~23.9 ms** | **2508** | **~141.7 µm** |
| S33 | 33.1 ms | 1809 | ~196.5 µm |
| S50 | 49.8 ms (50 ms exposure) | — | ~128.9 µm — 1 movie, 47 trajectories |

---

## 1. How the cleaned dataset divides by setting

The cleaned retained dataset is 77,184 trajectories in 274 movies across 23 wells.

Trajectories:

| cell line | S20 | S24 | S33 | S50 |
|---|---|---|---|---|
| Calu-3 | 10,485 | **29,916** | 4,642 | 0 |
| LLC | 32,094 | 0 | 0 | 47 |

Movies:

| cell line | S20 | S24 | S33 | S50 |
|---|---|---|---|---|
| Calu-3 | 45 | **129** | 11 | 0 |
| LLC | 88 | 0 | 0 | 1 |

**The cell line and the setting are almost perfectly confounded in this dataset.** Every
LLC movie is S20 (bar the single S50 movie) and no LLC movie is S24. The two populations
below therefore cannot both be "the same analysis on a different setting": S24 is a
Calu-3-only population, and S20 is dominated by LLC.

---

## 2. Proposed primary population — S24, Calu-3

`tables/S24_Calu3_*.csv`

**29,916 trajectories — 38.76 % of the cleaned retained dataset — in 129 movies,
13 wells, 2 sessions (D1 and D2), 4 biological conditions.**

Single-state 24,569 · multi-state 5,347 (17.87 %).

### Per well

| well | virus | state | day | inoculum | movies | trajectories | multi-state frac |
|---|---|---|---|---|---|---|---|
| Calu3_D1_W1 | Wuhan | na | D1 | 1 µL | 4 | 643 | 0.263 |
| Calu3_D1_W2 | Wuhan | na | D1 | 1 µL | 5 | 1,892 | 0.140 |
| Calu3_D1_W3 | NL63 | inactive | D1 | 5 µL | 14 | 2,087 | 0.126 |
| Calu3_D1_W4 | NL63 | inactive | D1 | 10 µL | 10 | 1,704 | 0.126 |
| Calu3_D1_W5 | NL63 | active | D1 | 5 µL | 13 | 1,883 | 0.088 |
| Calu3_D1_W6 | NL63 | active | D1 | 10 µL | 9 | 2,491 | 0.095 |
| Calu3_D1_W7 | Omicron | na | D1 | 5 µL | 13 | 3,611 | 0.207 |
| Calu3_D1_W8 | Omicron | na | D1 | 2 µL | 10 | 2,526 | 0.154 |
| Calu3_D2_W1 | Wuhan | na | D2 | 1 µL | 14 | 5,204 | 0.292 |
| Calu3_D2_W2 | Wuhan | na | D2 | 1 µL | 10 | 2,800 | 0.314 |
| Calu3_D2_W3 | NL63 | inactive | D2 | 10 µL | 14 | 3,077 | 0.108 |
| Calu3_D2_W4 | NL63 | inactive | D2 | 10 µL | 10 | 1,736 | 0.082 |
| **Calu3_D2_W5** | NL63 | active | D2 | 10 µL | **3** | **262** | 0.103 |

**Three Calu-3 D2 wells disappear entirely at S24** — D2_W6 (NL63 active), D2_W7 and
D2_W8 (both Omicron) are S20-only — and D2_W5 survives with only 3 of its 14 movies.

### Per virus, day and acquisition window

| virus | movies | wells | trajectories | multi-state frac |
|---|---|---|---|---|
| NL63 (both states) | 73 | 7 | 13,240 | 0.104 |
| Omicron BA.1 | 23 | 2 | 6,137 | 0.185 |
| Wuhan | 33 | 4 | 10,539 | 0.269 |

| day | movies | wells | trajectories | multi-state frac |
|---|---|---|---|---|
| D1 | 78 | 8 | 16,837 | 0.145 |
| D2 | 51 | 5 | 13,079 | 0.222 |

| window | movies | wells | trajectories | multi-state frac |
|---|---|---|---|---|
| t0 | 105 | 12 | 24,742 | 0.172 |
| 30 min | 24 | 6 | 5,174 | 0.211 |

Trajectories by condition × day × window:

| condition | D1 t0 | D1 30min | D2 t0 | D2 30min |
|---|---|---|---|---|
| Calu-3 NL63 active | 3,853 | 521 | 262 | 0 |
| Calu-3 NL63 inactive | 3,398 | 393 | 3,963 | 850 |
| Calu-3 Omicron BA.1 | 4,722 | 1,415 | **0** | **0** |
| Calu-3 Wuhan | 1,892 | 643 | 6,652 | 1,352 |

### Feature completeness

Completeness is defined exactly as the clustering pipeline defines eligibility —
`Preprocessor.eligible_index`, applied after the same conditional redundancy reduction —
so these are the populations each representation would actually be fitted on.

| representation | columns | dropped as redundant | eligible | fraction | incomplete |
|---|---|---|---|---|---|
| F1 | 6 | — | 29,916 | **1.0000** | 0 |
| F2 | 6 | `occupancy_entropy` | 29,916 | **1.0000** | 0 |
| F3 | 5 | — | 29,512 | 0.9865 | 404 |
| F1+F2 | 11 | `occupancy_entropy` + `global_D_dcmss_gap_aware…` | 29,916 | **1.0000** | 0 |
| F1+F3 | 11 | — | 29,512 | 0.9865 | 404 |
| F2+F3 | 11 | `occupancy_entropy` | 29,512 | 0.9865 | 404 |
| F1+F2+F3 | 16 | `occupancy_entropy` + `global_D_dcmss_gap_aware…` | 29,512 | 0.9865 | 404 |

A single descriptor accounts for every exclusion: **`half_mobility_change_normalized`,
missing on 404 trajectories (1.35 %)**, because the early and late halves do not both
yield enough pairs for an apparent-D estimate. No other primary descriptor has a single
missing value in this population. Every representation retains all 129 movies, all 13
wells and all 5,347 multi-state trajectories.

### Which biological comparisons remain supported

Support threshold: ≥ 3 movies and ≥ 50 trajectories on each side.
`tables/S24_Calu3_supported_comparisons.csv` — **13 of 14 listed comparisons supported.**

Repeatability (D1 vs D2):

| condition | wells D1/D2 | movies D1/D2 | trajectories D1/D2 | supported | well-replicated both sides |
|---|---|---|---|---|---|
| NL63 inactive | 2 / 2 | 24 / 24 | 3,791 / 4,813 | yes | **yes** |
| Wuhan | 2 / 2 | 9 / 24 | 2,535 / 8,004 | yes | **yes** |
| NL63 active | 2 / **1** | 22 / **3** | 4,374 / **262** | yes (marginal) | no |
| **Omicron** | 2 / **0** | 23 / **0** | 6,137 / **0** | **no** | no |

Between-condition: all 6 pairs supported and well-replicated on both sides.
Acquisition window (t0 vs 30 min): all 4 supported; well-replicated on both sides for
NL63-inactive and Wuhan only.

**The cost of restricting to S24 is the Omicron repeatability check.** Omicron on D2 is
entirely S20, so within this population Omicron exists only on D1 and its day-to-day
reproducibility cannot be assessed at all. NL63-active repeatability survives only as
3 movies in 1 well against 22 movies in 2 wells — it clears the numeric threshold but is
not replicated at the well level and should be treated as weak. This mirrors the finding
of Addendum 2, where the Omicron D1/D2 comparison was flagged `fully_confounded_with_setting`
for all 330 models; the restriction to S24 does not create that problem, it makes the
existing confound visible as an absence.

Against that cost, **all six between-condition comparisons — including Wuhan vs Omicron,
NL63 active vs inactive, and both against each other — become setting-matched and
well-replicated**, which they were not in the pooled analysis.

---

## 3. S20 — potential held-out extension population

`tables/S20_all_*.csv` and `tables/S20_Calu3_*.csv`

### S20, all cell lines

**42,579 trajectories (55.17 % of the cleaned dataset), 133 movies, 11 wells,
2 sessions, 5 conditions.** Single-state 35,037 · multi-state 7,542 (17.71 %).

| day | movies | wells | trajectories |
|---|---|---|---|
| D1 | 88 | 7 | 32,094 — **all LLC** |
| D2 | 45 | 4 | 10,485 — **all Calu-3** |

Feature completeness 0.9896–1.0000; 441 trajectories missing
`half_mobility_change_normalized`, plus 2 missing
`global_D_dcmss_gap_aware_time_weighted_mean`.

**Day and cell line are perfectly confounded in S20**: every S20 D1 well is LLC and every
S20 D2 well is Calu-3. Consequently **not one of the five D1-vs-D2 repeatability
comparisons is available** — each has zero movies on one side. Ten between-condition
comparisons are supported and well-replicated, and five t0-vs-30min comparisons are
supported.

This makes S20 a genuinely useful held-out set for **between-condition** structure,
including the four cross-cell-line pairs that Addendum 2 found could not be formed at a
matched setting anywhere in the pooled data. It is useless as a **repeatability** check.

### S20, Calu-3 only

**10,485 trajectories (13.58 %), 45 movies, 4 wells, 1 session (D2 only), 2 conditions**
(NL63 active, Omicron). Completeness ≥ 0.9997.

Only 3 of 5 listed comparisons are supported, and the only between-condition one is
NL63-active vs Omicron. Because every well is D2, no repeatability comparison exists.
Its value is narrow but specific: **these are the Omicron and NL63-active D2 wells that
S24 loses**, so S20-Calu-3 is where an S24-fitted model's behaviour on those wells can be
examined.

---

## 4. S33 — potential robustness population

`tables/S33_all_*.csv`

**4,642 trajectories (6.01 %), 11 movies, 2 wells (Calu3_D1_W1 and Calu3_D1_W2),
1 session, 1 condition (Calu-3 Wuhan), t0 only.** Multi-state 726 (15.64 %).
Completeness 0.9879–1.0000; 56 trajectories missing `half_mobility_change_normalized`.

**No comparison of any kind is supported** — there is one condition, one day and one
acquisition window. S33 cannot test biology. What it can test is **transfer**: it is the
same condition and the same two wells as part of the S24 Wuhan D1 population, acquired at
a different setting, so it is the natural held-out set for asking whether an S24-fitted
preprocessing, PCA and clustering model assigns the same wells to the same clusters when
the acquisition setting changes. That is exactly the acquisition-sensitivity question of
Addendum 1 §7, now answerable with a model fitted on homogeneous data rather than on a
mixture.

Note that these 11 movies carry the imaging-order confound documented in Addendum 1:
in D1_W2 the setting change coincides with the first-half/second-half split of the
imaging session, and in D1_W1 it coincides with the t0/30-min split.

---

## 5. Population overview

`tables/population_overview.csv`

| population | role | trajectories | % of cleaned | movies | wells | sessions | conditions | multi-state | min completeness | supported comparisons |
|---|---|---|---|---|---|---|---|---|---|---|
| **S24, Calu-3** | **proposed primary** | **29,916** | **38.76 %** | 129 | 13 | 2 | 4 | 5,347 | 0.9865 | **13 / 14** |
| S20, all | held-out extension | 42,579 | 55.17 % | 133 | 11 | 2 | 5 | 7,542 | 0.9896 | 15 / 20 |
| S20, Calu-3 | setting-matched extension | 10,485 | 13.58 % | 45 | 4 | 1 | 2 | 1,436 | 0.9997 | 3 / 5 |
| S33, all | robustness / transfer | 4,642 | 6.01 % | 11 | 2 | 1 | 1 | 726 | 0.9879 | 0 / 2 |

S24 and S20 together cover 93.9 % of the cleaned dataset; S33 adds the remaining 6.0 %
bar the single S50 movie (47 trajectories).

Movies per condition and setting, whole cleaned dataset
(`tables/condition_by_setting_movies.csv`):

| condition | S20 | S24 | S33 | S50 |
|---|---|---|---|---|
| Calu-3 NL63 active | 21 | 25 | 0 | 0 |
| Calu-3 NL63 inactive | 0 | **48** | 0 | 0 |
| Calu-3 Omicron BA.1 | 24 | 23 | 0 | 0 |
| Calu-3 Wuhan | 0 | 33 | 11 | 0 |
| LLC NL63 active | 23 | 0 | 0 | 1 |
| LLC NL63 inactive | 24 | 0 | 0 | 0 |
| LLC Wuhan | 41 | 0 | 0 | 0 |

Only two conditions — Calu-3 NL63-active and Calu-3 Omicron — appear at two settings in
comparable numbers. They are therefore the only two conditions in which an
acquisition-setting effect can be measured *within a condition* using more than the
11 Wuhan D1 movies, and both splits are also day splits.

---

## 6. Assessment and what I would flag before the next step

**The restriction is worth making.** 38.76 % of the data is a real cost, but S24 buys a
Calu-3-only, two-session, four-condition population in which every between-condition
comparison is setting-matched and well-replicated on both sides, with ≥ 98.65 %
completeness in every representation and only one descriptor responsible for any loss.
In the pooled analysis the headline cell-line contrast could not be made at a matched
setting at all, and the Omicron D1/D2 comparison was confounded for all 330 models. S24
removes the setting as an explanation for every comparison it retains.

**Three things to decide before fitting.**

1. **Omicron loses its repeatability check entirely, and NL63-active nearly so.** Within
   S24, only NL63-inactive and Wuhan have well-replicated D1/D2 repeatability. If
   repeatability is to be a selection criterion in the next analysis — as Addendum 2
   recommended — it will rest on two conditions rather than four. The alternative, keeping
   Omicron D2 by admitting S20, reintroduces exactly the confound S24 is meant to remove.
2. **Calu3_D2_W5 contributes 3 movies and 262 trajectories.** It is the sole NL63-active
   D2 well in S24. Including it lets that repeatability comparison clear the numeric
   threshold while being unreplicated at the well level; excluding it makes the absence
   explicit. I would include it and flag it, never report it as a clean result, and never
   let it drive model selection.
3. **The 404 trajectories missing `half_mobility_change_normalized` make F3-containing
   representations fit on a 1.35 % smaller population than F1 or F2.** This is the same
   small asymmetry as in the pooled analysis and is not a reason to drop the descriptor,
   but cross-representation comparisons should use the common eligible population where
   they are compared directly.

**Out of scope, confirmed.** This inventory does not reconnect fragmented trajectories
and proposes no trajectory-reconstruction method. Fragmentation differences between
settings remain a property of the data as exported by TrackMate, and addressing them
would require the original microscopy data and separate TrackMate validation.

**Not started.** No preprocessing, scaling, PCA or clustering has been fitted on any of
these populations. The intended next step — repeating the primary clustering analysis on
S24 with unchanged descriptor definitions and refitted preprocessing, scaling, PCA and
clustering — awaits review.

---

## 7. Outputs

All under `cleaned_data/homogeneous_acquisition_inventory_v1/tables/`.

| file | contents |
|---|---|
| `population_overview.csv` | the four populations side by side |
| `condition_by_setting_movies.csv` | condition × setting coverage, whole dataset |
| `<tag>_inventory_by_well.csv` | per-well counts, inoculum, multi-state fraction |
| `<tag>_inventory_by_virus.csv` / `_by_day.csv` / `_by_acq_window.csv` / `_by_condition.csv` | breakdowns |
| `<tag>_inventory_condition_x_day_x_window.csv` | three-way cross-tabulation |
| `<tag>_multistate_counts.csv` | single-state versus multi-state |
| `<tag>_feature_completeness.csv` | eligibility per fingerprint representation |
| `<tag>_feature_completeness_per_column.csv` | missing values per descriptor |
| `<tag>_supported_comparisons.csv` | every comparison with counts and support flags |

with `<tag>` ∈ {`S24_Calu3`, `S20_all`, `S20_Calu3`, `S33_all`}.
