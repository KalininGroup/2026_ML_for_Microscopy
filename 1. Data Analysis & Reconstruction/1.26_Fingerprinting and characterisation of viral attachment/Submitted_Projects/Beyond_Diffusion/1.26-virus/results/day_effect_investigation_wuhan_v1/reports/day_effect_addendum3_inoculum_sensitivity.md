# Addendum 3 — Dedicated inoculum sensitivity investigation

Preparatory task 1 of 2, requested before the homogeneous-acquisition clustering analysis.

Scripts: `fingerprint/run/d10_inoculum.py`, `fingerprint/run/d10b_confound.py`
Module: `fingerprint/dayfx/wide.py`
Tables: `tables/t10_*.csv` · Figures: `figures/inoculum/`
Logs: `logs/task10_inoculum.txt`, `logs/task10b_confound.txt`

Nothing was refitted. No descriptor definition was changed. No batch correction was
applied. No movie was excluded from any dataset — every restriction below exists only
inside the comparison definitions of the analysis scripts.

---

## 1. What this analysis can and cannot establish

The recorded **inoculum volume is a volume, not a measured viral concentration**. Two
wells that received different volumes of the same preparation are expected to have
received different delivered doses, but the delivered dose was never measured, the
preparation titre is not recorded in the dataset, and settling, adsorption and local
cell density all intervene between pipette and coverslip. Nothing below is reported as
a measured concentration difference.

Each comparison also rests on a **single pair of wells**. A well-to-well difference and
a volume effect cannot be separated within one pair, so no causal inoculum effect is
claimed from any individual comparison. The only question the design supports is the
comparative one:

> Do well pairs that differ in recorded volume differ **more** than well pairs that
> share it, when both are measured the same way?

The answer, developed in §6, is **no** — and the apparent signal that suggests otherwise
turns out to track the experimental day.

---

## 2. Comparison design and what the design permits

Every comparison is restricted to the **t0 acquisition window** and to the acquisition
**setting(s) the two wells actually have in common**. Where a well's t0 movies span two
settings, only the shared ones enter.

`tables/t10_comparison_design.csv`

| pair | day | kind | inoculum A → B | shared setting | movies used A / B |
|---|---|---|---|---|---|
| NL63 inactive W3 vs W4 | D1 | **different** | 5 → 10 µL | S24 | 10 / 10 |
| NL63 inactive W3 vs W4 | D2 | same | 10 → 10 µL | S24 | 10 / 10 |
| NL63 active W5 vs W6 | D1 | **different** | 5 → 10 µL | S24 | 9 / 9 |
| NL63 active W5 vs W6 | D2 | same | 10 → 10 µL | S20 | 7 / 10 |
| Omicron W7 vs W8 | D1 | **different** | 5 → 2 µL | S24 | 9 / 10 |
| Omicron W7 vs W8 | D2 | same | 2 → 2 µL | S20 | 10 / 10 |
| Wuhan W1 vs W2 | D1 | same | 1 → 1 µL | S33 | 6 / 5 |
| Wuhan W1 vs W2 | D2 | same | 1 → 1 µL | S24 | 10 / 10 |

All eight are feasible at the ≥ 3 movies / ≥ 50 trajectories threshold. 145 distinct
movies enter the analysis.

**Three structural features of this design must be carried through every result below.**

1. **The inoculum contrast is confounded with day.** All three different-inoculum pairs
   are on D1, because on D2 the volumes were equalised. Four of the five same-inoculum
   pairs are the D2 wells. Only one same-inoculum pair sits on D1.
2. **The one within-D1 same-inoculum reference is the weakest pair in the set.** Wuhan
   D1 W1 vs W2 is available only at S33 (W1's t0 movies are all S33; W2's t0 movies
   split 5 S24 / 5 S33), giving 6 against 5 movies. It is also the pair affected by the
   imaging-order confound documented in Addendum 1 — in W2 the setting change coincides
   with the first-half/second-half split of the imaging session.
3. **Two same-inoculum pairs fall at S20 and one at S33**, so the "same" group is not
   measured at a single setting. Each pair is internally setting-matched, which is what
   the distance measures require, but the groups are not matched to each other.

---

## 3. Detection density, tracking and retention

Movie-level metrics: `tables/t10_movie_level_metrics.csv`
Metric-by-metric comparison: `tables/t10_metric_comparisons.csv`
Figures: `t10_density_strip.png`, `t10_retention_strip.png`, `t10_nspots_strip.png`,
`t10_fragmentation_strip.png`

Detected particle density per frame and per unit area, well B / well A:

| pair | density ratio | tracks / 1000 detections | retention Δ (pp) | median detections per retained track |
|---|---|---|---|---|
| **NL63 inact D1, 5 → 10 µL** | **2.22** | 0.51 | −7.9 | 1.37 |
| **NL63 act D1, 5 → 10 µL** | **1.30** | 0.99 | +3.0 | 1.06 |
| **Omicron D1, 5 → 2 µL** | **1.08** | 1.05 | +0.8 | 0.62 |
| NL63 inact D2, 10 → 10 µL | 0.82 | 1.08 | −1.3 | 0.84 |
| NL63 act D2, 10 → 10 µL | **0.41** | 1.55 | +2.3 | 0.87 |
| Omicron D2, 2 → 2 µL | **0.58** | 1.09 | −7.5 | 1.00 |
| Wuhan D1, 1 → 1 µL | **1.97** | 2.00 | −13.4 | 0.63 |
| Wuhan D2, 1 → 1 µL | 0.95 | 0.72 | +1.4 | 1.13 |

**Density does not track the recorded volume.** The one pair whose density ratio is close
to its volume ratio is NL63-inactive D1 (volume 2×, density 2.22×). But NL63-active D1
doubles the volume for a 1.30× density change; Omicron D1 *reduces* the volume by 2.5×
and the density rises slightly (1.08×); and the largest density differences in the whole
set — 2.4× for NL63-active D2 and 1.97× for Wuhan D1 — occur between wells that received
**identical** volumes. Two same-volume wells differ in density by as much as any
different-volume pair does.

Counting the metrics whose between-well difference exceeds the ordinary within-well
movie spread (`|Δ| / pooled within-well SD`, `tables/t10_pair_summary.csv`):

| pair | kind | metrics > 1 SD | > 2 SD | of |
|---|---|---|---|---|
| NL63 inact D1 | different | 21 | 1 | 54 |
| NL63 act D1 | different | 12 | 0 | 53 |
| Omicron D1 | different | 8 | 2 | 56 |
| NL63 inact D2 | same | 2 | 0 | 58 |
| **NL63 act D2** | **same** | **27** | **8** | 54 |
| Omicron D2 | same | 4 | 1 | 54 |
| **Wuhan D1** | **same** | **16** | **3** | 52 |
| Wuhan D2 | same | 2 | 0 | 57 |

The two highest counts in the table belong to **same-inoculum** pairs. The ordering is
by day far more than by volume: the four D1 pairs score 21, 16, 12, 8 and the four D2
pairs score 27, 4, 2, 2 — with NL63-active D2 the one large exception, driven by a 2.4×
density difference and a 3.5× difference in median `D_effective_100ms` between two wells
that received the same 10 µL.

Gap fraction, spot quality and SNR move very little anywhere (ratios 0.80–1.11 across all
eight pairs), so none of these differences is attributable to a detection-quality failure
in one well of a pair.

---

## 4. DC-MSS state occupancies, original and final

`tables/t10_movie_level_metrics.csv` (`orig_frac_*`, `origclass_retained_frac_*`,
`final_frac_*`), figure `t10_final_occupancy_by_well.png`,
distances in `tables/t10_pair_distances.csv` under
`model_id = DCMSS_time_weighted_occupancy` and `DCMSS_dominant_final_state`.

Between-well distance divided by the within-well movie distance, computed directly on the
time-weighted DC-MSS mixtures — no clustering involved:

| pair | kind | JS (time-weighted occupancy) | ratio to within-well | JS (dominant state) | ratio |
|---|---|---|---|---|---|
| **NL63 inact D1** | different | **0.397** | **1.738** | 0.258 | 1.418 |
| NL63 act D1 | different | 0.248 | 1.044 | 0.195 | 1.053 |
| Omicron D1 | different | 0.259 | 1.167 | 0.130 | 1.036 |
| NL63 inact D2 | same | 0.244 | 1.112 | 0.187 | 0.872 |
| NL63 act D2 | same | 0.210 | 1.064 | 0.215 | 1.093 |
| Omicron D2 | same | 0.202 | 0.917 | 0.240 | 0.973 |
| Wuhan D1 | same | 0.252 | 0.959 | 0.213 | 1.179 |
| Wuhan D2 | same | 0.199 | 0.998 | 0.225 | 0.958 |

One pair stands out on the occupancy measure — NL63-inactive D1, where the 10 µL well has
2.74× the immobile fraction and 0.47× the free fraction of the 5 µL well. That is the
single strongest candidate for an inoculum-associated difference anywhere in the dataset,
and it is also the pair with the strongest density difference. Every other
different-inoculum pair sits at 1.04–1.17, inside the range spanned by the same-inoculum
pairs (0.92–1.11).

The distinction between the original DC-MSS classification (`class_dcmss`) and the final
one (`class_final`) is preserved in the tables. The between-well pattern is the same in
both, so this is not an artefact introduced by the reclassification step.

---

## 5. Primary physical and temporal descriptors

Trajectory-level Cliff's delta for the 16 primary descriptors, mean of the absolute values
per pair (`tables/t10_metric_comparisons.csv`, `level = trajectory`):

| pair | kind | mean &#124;δ&#124; |
|---|---|---|
| **NL63 inact D1** | different | **0.137** |
| **NL63 act D2** | **same** | **0.111** |
| Wuhan D2 | same | 0.095 |
| NL63 act D1 | different | 0.078 |
| Wuhan D1 | same | 0.077 |
| Omicron D1 | different | 0.072 |
| NL63 inact D2 | same | 0.032 |
| Omicron D2 | same | 0.028 |

Again the two groups interleave. The largest single effect is in NL63-inactive D1
(δ = +0.355 on `global_D_dcmss_gap_aware_time_weighted_mean`, +0.343 on
`D_effective_100ms`), but the second-largest set belongs to a same-inoculum pair
(NL63-active D2, δ = −0.219 and −0.209 on the same two descriptors). All effects are
small to moderate in the conventional reading of δ; none approaches 0.5.

`switching_rate_per_s` and `occupancy_entropy` show essentially no between-well movement
anywhere (|δ| ≤ 0.09), which is expected given that the majority of trajectories are
single-state. Their movie-level medians are identically zero across all movies in several
pairs, so the corresponding `|Δ|/SD` entries are undefined and are reported as NaN rather
than as zero difference.

---

## 6. Cluster prevalence across all 330 fitted models — the main result

`tables/t10_pair_distances.csv` (2,656 rows), `tables/t10_pair_summary.csv`,
`tables/t10_kind_contrast_by_model.csv`, figures `t10_ratio_by_pair.png`,
`t10_absolute_js_by_pair.png`, `t10_ratio_ecdf_by_kind.png`

All 330 saved partitions were read, never refitted. For each the cluster-prevalence
profile of every movie was formed, and the median between-well movie distance was divided
by the median within-well movie distance. Movie-level and well-level aggregation are
reported separately and never mixed; since each side of every pair is a single well, only
the well **centroid** distance is defined at the well level, and no within-group well
reference is invented.

**Raw group comparison, median over the 330 models:**

| | between/within ratio | absolute JS | well-centroid JS |
|---|---|---|---|
| different inoculum (3 pairs) | **1.057** | 0.259 | 0.155 |
| same inoculum (5 pairs) | **0.996** | 0.273 | 0.111 |
| per-model difference | +0.058 (222/330 models positive) | −0.014 | +0.044 |

Taken alone this looks like a modest inoculum effect: different-volume pairs separate
about 6 % more than the within-well reference, same-volume pairs not at all. Note already
that the **absolute** JS distance runs the other way — same-inoculum pairs are marginally
farther apart in absolute terms (0.273 vs 0.259) and only look closer once each is scaled
by its own within-well spread.

**The same eight pairs regrouped by day** (`tables/t10_kind_vs_day_contrast.csv`,
figure `t10b_kind_vs_day_confound.png`):

| | between/within ratio |
|---|---|
| D1 (4 pairs) | **1.084** |
| D2 (4 pairs) | **0.977** |
| per-model difference | **+0.102 (277/330 models positive)** |

**The day contrast is roughly twice the inoculum contrast and holds in 277 of 330 models
against 222 of 330.** The two groupings describe the same eight pairs; the design cannot
assign the effect to one of them, but the day split is the cleaner and larger of the two.

**Within D1 — the only day on which both kinds exist:**

| | between/within ratio |
|---|---|
| different inoculum, D1 (3 pairs) | 1.057 |
| same inoculum, D1 (1 pair: Wuhan W1 vs W2 at S33) | **1.163** |
| per-model difference | **−0.111; different-inoculum exceeds same-inoculum in only 46 of 330 models** |

Within D1 the direction **reverses**. The single same-inoculum pair available on that day
separates more than all three different-inoculum pairs, in 284 of 330 models. Within D2
the contrast cannot be formed at all — D2 contains no different-inoculum well pair — and
it is left undefined rather than assigned a value.

Per pair, median over models:

| day | kind | pair | ratio (IQR) | JS | well centroid |
|---|---|---|---|---|---|
| D1 | same | **Wuhan W1 vs W2** | **1.163** (1.102–1.248) | 0.280 | 0.160 |
| D1 | different | NL63 inact W3 vs W4 | 1.128 (1.006–1.243) | 0.304 | 0.180 |
| D1 | different | Omicron W7 vs W8 | 1.061 (1.010–1.125) | 0.239 | 0.154 |
| D2 | same | NL63 act W5 vs W6 | 1.058 (0.990–1.116) | 0.266 | 0.136 |
| D1 | different | NL63 act W5 vs W6 | 1.032 (1.000–1.068) | 0.255 | 0.149 |
| D2 | same | Wuhan W1 vs W2 | 1.004 (0.940–1.114) | 0.266 | 0.128 |
| D2 | same | Omicron W7 vs W8 | 0.964 (0.934–0.996) | 0.290 | 0.054 |
| D2 | same | NL63 inact W3 vs W4 | 0.961 (0.916–1.022) | 0.242 | 0.075 |

The largest ratio in the set is a same-inoculum pair; the four smallest are all D2. The
ordering is by day, with the inoculum label scattered through it.

One measure does separate the groups more consistently: the **well-centroid** distance
(0.155 different vs 0.111 same). But it has the same confound — the four lowest centroid
distances are all D2 pairs — and with one well per side it rests on no replication
whatsoever at the level it is computed.

---

## 7. Answer to the question posed

> Do different-inoculum comparisons systematically exhibit larger differences than
> same-inoculum comparisons?

**No, not in a way this design can establish.** Specifically:

- The raw different-vs-same difference is real but small (+0.058 in the distance ratio,
  222/330 models) and is **entirely confounded with experimental day**, which produces a
  larger and more consistent contrast over the identical eight pairs (+0.102, 277/330).
- In the only within-day version of the contrast the design permits, the direction
  **reverses**: within D1 the same-inoculum pair separates more than the different-inoculum
  pairs in 284 of 330 models. That reference pair is weak (6 vs 5 movies at S33, and it
  carries the imaging-order confound of Addendum 1), so this reversal should not be read
  as evidence of a negative inoculum effect either — only as evidence that the positive
  one does not survive day stratification.
- Pair by pair, the same-inoculum group contains both the largest distance ratio
  (Wuhan D1, 1.163) and the largest count of descriptors exceeding the within-well spread
  (NL63-active D2, 27 of 54), and the same-inoculum group has the larger **absolute** JS
  distance. Well pairs that received identical volumes differ by up to 2.4× in detected
  particle density.
- Detected density does not scale with recorded volume in five of the eight pairs,
  confirming in this dataset the standing caution that recorded volume is not delivered
  dose.

### What remains genuinely open

**NL63-inactive D1, 5 µL vs 10 µL, is the one comparison that behaves as an inoculum
effect would.** It has the only density ratio close to its volume ratio (2.22× for 2×
volume), much the largest DC-MSS occupancy shift of any pair (ratio 1.738; immobile
fraction 2.74×, free fraction 0.47×), the largest trajectory-level effect sizes
(δ = 0.36 on occupancy-weighted D), and the second-largest cluster-prevalence ratio
(1.128). It is one pair of wells on one day: the evidence is consistent with a dose
effect and equally consistent with these two wells simply differing. It should not be
used to support a dose claim, and it should not be forgotten either — if the project ever
acquires a third day, this is the comparison to repeat.

### Practical consequence for the next analysis

Inoculum volume cannot be shown here to drive the fingerprint distributions, so the
homogeneous-acquisition population does **not** need to be stratified by volume, and
doing so would cost most of the available data for no demonstrated benefit. Volume should
instead be **recorded as a covariate** on every comparison so that any future result which
happens to align with the volume layout can be checked against it — in the S24 population
the volume layout aligns almost exactly with the well layout, so a between-well effect and
a volume effect will remain inseparable there.

---

## 8. Confirmed, plausible, unresolved

**Confirmed by these data**
- Recorded inoculum volume does not predict detected particle density (five of eight pairs
  move in the wrong direction or by the wrong magnitude).
- Same-volume well pairs differ as much as different-volume well pairs on every aggregate
  measure computed here; the two groups interleave on all of them.
- The apparent different-vs-same signal is confounded with experimental day, and the day
  grouping explains the eight pairs better than the volume grouping does.
- D1 well pairs separate more than D2 well pairs across 277 of 330 fitted models
  (this is consistent with, and additional to, the day effect documented in Addendum 1).

**Plausible but not established**
- A genuine dose effect in NL63-inactive on D1 (§7).
- A contribution of the acquisition setting to the D1-vs-D2 pair contrast, since the D1
  pairs sit at S24 and S33 and two of the four D2 pairs sit at S20. The within-D1 Wuhan
  pair at S33 is simultaneously the least-replicated and most setting-peculiar comparison
  in the set.

**Unresolved**
- Whether any inoculum effect exists at all, which this design cannot answer: there is no
  day on which both a different-volume and a well-replicated same-volume comparison exist
  in the same condition at the same setting.
- Whether the D1-pair-versus-D2-pair difference reflects the day, the setting, or the
  volume equalisation that happened to coincide with the second day.

---

## 9. Outputs

| file | contents |
|---|---|
| `tables/t10_comparison_design.csv` | the 8 pairs, settings, feasibility |
| `tables/t10_movie_level_metrics.csv` | 145 movies × all movie-level metrics |
| `tables/t10_metric_comparisons.csv` | per pair per metric, movie and trajectory level |
| `tables/t10_pair_distances.csv` | 2,656 rows: 330 models + 2 DC-MSS references × 8 pairs |
| `tables/t10_pair_summary.csv` | one row per pair, all levels of evidence |
| `tables/t10_kind_contrast_by_model.csv` | per-model different-minus-same contrast |
| `tables/t10_kind_vs_day_contrast.csv` | the confound analysis of §6 |
| `tables/t10_pair_ratio_by_day_and_kind.csv` | per-pair ratios grouped by day and kind |
| `figures/inoculum/` | 10 figures |
