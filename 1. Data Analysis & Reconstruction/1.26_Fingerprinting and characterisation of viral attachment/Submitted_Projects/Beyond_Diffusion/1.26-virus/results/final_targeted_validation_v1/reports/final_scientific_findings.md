# Final scientific findings — targeted validation of single-virus surface-motion phenotypes

*Calu-3 and LLC-MK2 cells; SARS-CoV-2 (Wuhan, Omicron BA.1) and HCoV-NL63 (active / inactive). Every number below is generated from the CSV tables in `final_targeted_validation_v1/tables/`. Nothing was refitted: no new clustering, PCA or feature extraction was run; existing outputs were not modified (corrections are written as new files).*

**How to read the tables.** The replicate unit is the **well**; trajectories and movies are never treated as independent replicates and **no trajectory-level hypothesis test is used** — differences are descriptive. `✓` = *complete well separation* (every well of one condition lies above every well of the other, for that specific pair). `✓†` = separated, but one side is a single well (not meaningful as replication). `(a/b)` = number of wells on each side. `pp` = percentage points. "Conditional" prevalence = share of the *multi-state* trajectories; "unconditional" = share of *all* trajectories of the population; "global" = share of all trajectories for models fitted on all trajectories. `FULL*` = model fitted on all populations, including these — comparisons with FULL models are **not held-out validation**. "Duration" always means **observation duration** (how long a particle was tracked), not the lifetime of an attachment event.

---

## 1. Executive summary — the five best-supported findings

1. **Immobile-type phenotypes are enriched in NL63-inactive relative to Wuhan, replicated on three independent populations.** PF11 (predominantly immobile trajectories): inactive − Wuhan = **+12.66 / +6.76 / +11.92 pp** (Calu-3 D1, Calu-3 D2, LLC-MK2), complete well separation in all three; PF10 (multi-state trajectories dominated by confined→immobile transitions), conditional: **+21.1 / +9.3 / +14.0 pp**, all separated. NL63-active sits in between in all three populations (Wuhan < active < inactive). Both survive all seven population-selection filters in sign *and* separation (§5). Caveats: FULL models (not held-out); the *unconditional* PF10 contrast reverses on D2 and LLC; mean immobile *occupancy* itself reverses on D2 (§5).
2. **SARS-CoV-2 trajectories show more state switching than NL63, but on Calu-3 D1 this is mostly an observation-duration effect.** Raw equal-well multi-state excess (Wuhan − NL63) shrinks after direct standardisation to a common duration distribution: D1 vs active 10.98 → **1.81 pp (separation lost)**, vs inactive 7.56 → **3.17 pp (kept)**. On **Calu-3 D2** (20.0 → 5.5 vs active — a single well, weakly supported — and 20.8 → 8.2 pp vs inactive) and **LLC-MK2** (16.4 → 11.0 and 17.2 → 11.9 pp; separated in every duration stratum, and +5.3 pp in the first 1 s alone) a duration-independent component remains, at roughly half the raw size. Omicron behaves like Wuhan (§4).
3. **PF07 — long-observed, immobile-dominated trajectories — is enriched in Wuhan versus inactive NL63 on both Calu-3 S24 days** (4.37 % vs 1.10 % and 9.57 % vs 1.48 %; both separated; median observation ≈ 30 s) and is stable under all filters. It is an S24-fitted model, so it cannot be evaluated on LLC-MK2, and it correlates with detected-particle density (ρ = 0.64), so a density/observation confound is plausible (§6.1).
4. **The Wuhan D1→D2 "day effect" is specific to Wuhan and coincides with detected density and observation duration.** Across 31 catalogue families the median absolute D1→D2 change is 2.16 pp for Wuhan vs 0.38 pp for NL63-inactive (global models), larger for Wuhan in ~90 % of families. D2 Wuhan movies have ≈ 1.8× the detected-particle density of D1 W2 and 2× the median observation duration. In a density-overlap subset the D1/D2 gap shrinks but does not vanish (multi-state 14.2 % vs 25.4 %; 5 vs 7 movies, D1 a single well). Density is **not** virus concentration and no causal claim is made (§6.1).
5. **NL63-active phenotype composition differs between Calu-3 and LLC-MK2 and persists after restriction to t0 and duration control** (conditional, Calu-3 − LLC at t0: PF10 **+10.4**, PF33 **+4.2**, PF30 **−8.4**, PF18 **−2.8** pp; PF30/PF33 keep sign *and* separation in every informative check — 7/7; the other two checks are <1 s strata containing no phenotype trajectories). Cell line is confounded with session (Calu-3 D2 vs LLC D1), so this is **not** an isolated cell-line effect (§6.2).

**Weakened or not supported:** PF25 (Omicron − Wuhan +2.86 → +1.32 pp at t0, separation lost, no second population); PF08 and PF01 reverse on D2; PF20 and PF10 unconditional reverse; PF09 rests on a single active-NL63 observation on D2; PF30 is **not** absent from active NL63 (n = 0 on D1 but 1 on D2 and 37 on LLC); D_effective_100ms is fragile on D1 (§3, §5).

---

## 2. Direct answers to the hackathon questions

| Question | Answer (with the evidence) |
|---|---|
| **Do biological replicates (Calu-3 D1 vs D2) and wells of the same condition agree?** | **Partly.** *Within a day, wells agree well:* the headline contrasts are completely separated in 2 vs 2 wells (PF11, PF10, PF07, PF06, PF26 on D1 and D2). *Between days, direction usually agrees but magnitude changes:* PF11 +12.7 → +6.8 pp, PF07 +3.3 → +8.1 pp, PF30 +2.4 → +6.0 pp. Two families **contradict** across days (PF01: +11.95 vs −6.61 pp; PF08 conditional: +15.59 vs −1.89 pp), and Wuhan's catalogue prevalences move ~6× more between days than NL63-inactive's (§3, table "day stability"). |
| **Does a descriptor survive changing thresholds, minimum track length and frame interval?** | **Population-selection filters (frozen labels):** PF11, PF10 (conditional), PF07 and the multi-state/switching contrasts keep their sign in 7/7 filters (separation in most); PF25 shrinks under every filter; D_effective_100ms on D1 and immobile occupancy on D2 are **not** robust. **Immobility-reclassification threshold scaled ×0.5–×2** (≤ 1.6 % of segments change): multi-state/switching contrasts change by ≤ ~9 % and immobile occupancy by ≤ ~20 % (contrasts whose reference difference is near zero, such as D1 toward/away-from-immobile, are unstable); but dropping the reclassification entirely (original DC-MSS classes) enlarges the multi-state contrasts by 8–35 %, and flips the D2 immobile-occupancy sign and the D1 toward-immobile contrast. **Frame interval:** only the *earlier* reliability experiments address it (D_effective_100ms RMSE/IQR 0.043 under 2× down-sampling; common-lag D 2.9 % error) — **all 159 DC-MSS state-based descriptors were never perturbation-tested**, and S20/S24 differences in these data are confounded with day, session and cell line (§5). |
| **Is a condition difference larger than the well-to-well spread?** | For the headline contrasts, yes by the descriptive measure difference ÷ pooled within-condition well SD: PF11 +3.7 / +6.3 / +13.4; PF10 cond. +5.8 / +2.3 / +3.2; PF07 +1.4 / +13.5 (D1 / D2 / LLC where available). With only 2–3 wells per side that SD rests on 1–4 degrees of freedom and is itself imprecise — the ratio is a screening statistic, not inference. Where it is < 1.5 (e.g., PF07 on D1, PF11 inactive − active at D1 t0 = 0.34), the claim is downgraded. |
| **Does NL63-active vs inactive reveal differences?** | **Yes, modest and consistent in direction.** Inactive > active > Wuhan for PF11 (inactive − active +6.28 / +5.87 / +4.62 pp, separated in all three populations) and PF10 conditional. The multi-state fraction does **not** separate active from inactive (first-1 s window: 7.4 % vs 7.4 % on LLC). PF09 is slightly higher in active (+2.75 pp, D1) but its D2 support is a single observation. Because the particles differ by an unknown inactivation treatment, this is evidence of a *difference in particle behaviour*, not of its cause (§7). |
| **Can motion differences between variants and cell environments be characterised?** | **Variants (Wuhan vs Omicron):** small. Multi-state excess is equal (raw +2.07 pp, standardised +0.32 pp, neither separated); variant-enriched phenotypes (PF13, PF18, PF28, PF25; +2.9 to +4.7 pp) exist only on Calu-3 D1 S24 — Omicron has no Wuhan/inactive comparator on any other population — so they are **structurally unreplicable** here. **Cell environments:** Calu-3 vs LLC differ in NL63-active composition (PF10/PF33 higher in Calu-3, PF30/PF18 higher in LLC) and in Wuhan multi-state behaviour, all confounded with session (§6). |
| **Can results generate plausible cell-surface-interaction hypotheses?** | Yes — four literature-informed hypotheses with explicit alternatives and discriminating experiments (§7). None is a mechanistic claim. |

---

## 3. Replication and well-level validation

### 3.0 Corrections to the automatic catalogue (Task 0)

*HDBSCAN noise (`-1`) representatives.* The earlier noise test compared labels to the string `"noise"` while saved labels store integer `-1`, so noise clusters were treated as real. **Verified scope:** three families have a noise representative; the leak affected 7 of the 320 shortlisted clusters (7 shortlist-strategy rows). The source modules were fixed; the existing outputs were *not* overwritten. The corrected copy is `tables/t0_catalogue_corrected.csv` (columns `is_hdbscan_noise_label`, `final_shortlist_status`, `n_noise_members`).

| Family | Model family | Representative model | Cluster | Trajectories | Family size | Noise members | Non-noise members left | Status |
|---|---|---|---|---|---|---|---|---|
| PF15 | FULL | ms__F2F3__hdbscan__mcs68_ms10 | -1 | 124.0 | 5 | 5 | 0 | EXCLUDED - representative is HDBSCAN noise (label -1) |
| PF21 | S24 | ms__F1F2F3__hdbscan__mcs5_ms10 | -1 | 505.0 | 2 | 1 | 1 | EXCLUDED - representative is HDBSCAN noise (label -1) |
| PF29 | S24 | F2__hdbscan__mcs30_ms25 | -1 | 835.0 | 1 | 1 | 0 | EXCLUDED - representative is HDBSCAN noise (label -1) |

PF15 and PF29 are excluded outright. PF21 keeps one non-noise member, **but its representative was not re-chosen** (the catalogue was deliberately not rebuilt) — treat PF21 as unresolved. **None of the 18 priority families in this report is affected.** Whether the earlier Branch-B phenotype-discovery modules used the same string test was not re-checked (limitation).

*Wording.* "Directional reversals" → **state reversals (A→B→A; not a geometric direction reversal)**; "long-lived / short-lived / medium-duration" → **long-observed / short-observed / medium-observation**. Applied in the corrected copy (34 descriptive labels, 4 names, 7 reference-behaviour fields, 7 naming-evidence fields reworded).

*Denominators.* Primary and secondary populations: parent denominator = eligible-metadata count in 254/254 rows; multi-state labelled denominator = metadata multi-state count in 191/191 multi-state rows. Mismatches across all 315 audited rows: 11, all in ['P3_Calu3_D2_all_settings'] for S24-fitted models. Those 11 mismatches are expected: an S24-fitted model labels only S24 trajectories, while the pooled "D2 all settings" population (P3, which mixes settings) also contains S20 trajectories. For global models the labelled and parent denominators are identical (ratio 1.0000), so "conditional = unconditional" is correct only there; for multi-state models conditional (÷ multi-state) and unconditional (÷ all) prevalence are different quantities and are reported separately.

### 3.1 Verification of the six externally derived claims

| # | Claim | What the saved data show | Verdict |
|---|---|---|---|
| 1 | PF11 inactive − Wuhan = +12.66 / +6.76 / +11.92 pp, complete separation in D1, D2, LLC | **+12.66** (2/2 wells; diff ÷ SD 3.74), **+6.76** (2/2; 6.29), **+11.92** (2/3; 13.43); separated in all three. Inactive − active: +6.28 / +5.87 / +4.62 (separated; D1 t0 +2.38 not separated) | **Confirmed** exactly (FULL model → not held-out) |
| 2 | PF10 conditional ordering Wuhan < active < inactive in all three; unconditional inactive − Wuhan reverses on D2 and LLC | Conditional: D1 6.69 < 18.96 < 27.80; D2 20.79 < 25.93 < 30.05; LLC 16.71 < 21.95 < 30.71. Unconditional inactive − Wuhan: **+2.08** (D1, ✓), **−3.42** (D2, ✓), **−2.16** (LLC, not separated) | **Confirmed**; the unconditional reversal is a *denominator* effect (Wuhan has more multi-state trajectories) |
| 3 | PF07 enriched in Wuhan vs inactive on both S24 days, complete separation | D1 4.37 % vs 1.10 % (+3.27; 2/2; ÷SD 1.38 ✓); D2 9.57 % vs 1.48 % (+8.09; 2/2; 13.53 ✓) | **Confirmed**; D1 t0: +1.03 pp (Wuhan single well). S24 model → not evaluable on LLC |
| 4 | PF30 not observed in active NL63 on D1 but present elsewhere; do not claim exclusivity | D1 active **n = 0**; D2 active **n = 1** (3.70 % of 27 multi-state); LLC active **n = 37** (11.04 %); present in inactive and Omicron on D1 (15 and 40 trajectories) | **Confirmed — not exclusive.** The D1 Wuhan − active contrast (+5.61 pp) rests on zero active observations |
| 5 | PF25 Omicron − Wuhan decreases when restricted to t0 | +2.86 pp (2/2 wells, ÷SD 10.65 ✓) → **+1.32 pp** (2/1 wells, not separated). Representative is S24/F1__kmeans__k9 cluster 5; recurrence with the earlier F1 GMM k = 4 candidate was **not** established | **Confirmed (weakened)**; unavailable on other populations |
| 6 | PF09 active-NL63 enrichment persists conditionally on D2 but with only one active observation | D1: +2.75 pp (20/402 active multi-state; 2 wells; ✓). D2: +2.10 pp, but **1 of 27** active multi-state trajectories, one well | **Confirmed — D2 is not support** |

### 3.2 Evidence table (conditional / global prevalence; unconditional rows for multi-state families)

Priority families only. The contrast is the catalogue's own top-vs-bottom condition *selected on D1 S24* (so the D1 column is not independent evidence for it) plus the pair named in the external review. **Classes:** *replicated* = same sign in the primary population and ≥ 1 other adequately supported population (≥ 2 wells per side and ≥ 5 phenotype trajectories on the smaller side) with complete separation in both, and no adequately supported reversal; *partially supported* = same sign elsewhere without complete separation or adequate support; *contradicted* = sign reverses where adequately supported; *structurally unavailable* = S24-fitted model with no labels outside S24, or the comparator condition absent elsewhere. The "D2 S20" column is acquisition-different (S20, not S24), so a reversal there is weaker evidence than one on D2 S24.

| Family | Model | Contrast (a − b) | Prev. | D1 S24 | D2 S24 | LLC t0 | D2 S20 | D1 t0 | Evidence class |
|---|---|---|---|---|---|---|---|---|---|
| PF01 | S24 | Wuhan - NL63 inactive | global | +11.9 ✓ (2/2) | -6.6 (2/2) | – | – | +11.0 (1/2) | contradicted |
| PF03 | S24 | NL63 inactive - Omicron | cond. | +19.2 ✓ (2/2) | – | – | – | +17.2 (2/2) | structurally unavailable |
| PF03 | S24 | NL63 inactive - Omicron | uncond. | +1.9 ✓ (2/2) | – | – | – | +1.5 (2/2) | structurally unavailable |
| PF06 | S24 | NL63 inactive - Wuhan | global | +11.3 ✓ (2/2) | +5.9 ✓ (2/2) | – | – | +8.3 (2/1) | replicated |
| PF10 | FULL* | NL63 inactive - Wuhan | cond. | +21.1 ✓ (2/2) | +9.3 ✓ (2/2) | +14.0 ✓ (2/3) | – | +20.8 (2/1) | replicated |
| PF10 | FULL* | NL63 inactive - Wuhan | uncond. | +2.1 ✓ (2/2) | -3.4 ✓ (2/2) | -2.2 (2/3) | – | +2.4 (2/1) | contradicted |
| PF11 | FULL* | NL63 inactive - Wuhan | global | +12.7 ✓ (2/2) | +6.8 ✓ (2/2) | +11.9 ✓ (2/3) | – | +10.0 (2/1) | replicated |
| PF20 | S24 | NL63 inactive - Wuhan | cond. | +24.5 ✓ (2/2) | +4.9 (2/2) | – | – | +19.6 (2/1) | partially supported |
| PF20 | S24 | NL63 inactive - Wuhan | uncond. | +1.8 ✓ (2/2) | -9.5 ✓ (2/2) | – | – | +2.1 (2/1) | contradicted |
| PF07 | S24 | Wuhan - NL63 active | global | +4.0 ✓ (2/2) | +8.4 ✓† (2/1) | – | – | +1.8 (1/2) | partially supported |
| PF07 | S24 | Wuhan - NL63 inactive | global | +3.3 ✓ (2/2) | +8.1 ✓ (2/2) | – | – | +1.0 (1/2) | replicated |
| PF12 | S24 | Wuhan - NL63 active | cond. | +6.4 ✓ (2/2) | +10.3 ✓† (2/1) | – | – | +4.3 (1/2) | partially supported |
| PF12 | S24 | Wuhan - NL63 active | uncond. | +1.5 ✓ (2/2) | +3.2 ✓† (2/1) | – | – | +0.6 (1/2) | partially supported |
| PF30 | FULL* | Wuhan - NL63 active | cond. | +5.6 ✓ (2/2) | +6.0 ✓† (2/1) | +1.4 (3/2) | – | +5.3 (1/2) | partially supported |
| PF30 | FULL* | Wuhan - NL63 active | uncond. | +1.1 ✓ (2/2) | +2.6 ✓† (2/1) | +2.0 ✓ (3/2) | – | +0.7 (1/2) | partially supported |
| PF08 | FULL* | Wuhan - NL63 inactive | cond. | +15.6 ✓ (2/2) | -1.9 (2/2) | +13.2 ✓ (3/2) | – | +17.7 (1/2) | contradicted |
| PF08 | FULL* | Wuhan - NL63 inactive | uncond. | +5.1 ✓ (2/2) | +5.1 ✓ (2/2) | +6.1 ✓ (3/2) | – | +3.0 (1/2) | replicated |
| PF09 | S24 | NL63 active - Wuhan | cond. | +2.8 ✓ (2/2) | +2.4 ✓† (1/2) | – | – | +3.3 (2/1) | partially supported |
| PF09 | S24 | NL63 active - Wuhan | uncond. | +0.0 (2/2) | -0.0 (1/2) | – | – | +0.3 (2/1) | partially supported |
| PF09 | S24 | NL63 active - NL63 inactive | cond. | +2.8 ✓ (2/2) | +2.1 ✓† (1/2) | – | – | +2.7 (2/2) | partially supported |
| PF09 | S24 | NL63 active - NL63 inactive | uncond. | +0.2 (2/2) | +0.2 ✓† (1/2) | – | – | +0.2 (2/2) | partially supported |
| PF13 | S24 | Omicron - NL63 inactive | cond. | +4.7 ✓ (2/2) | – | – | – | +4.5 (2/2) | structurally unavailable |
| PF13 | S24 | Omicron - NL63 inactive | uncond. | +0.9 ✓ (2/2) | – | – | – | +0.9 (2/2) | structurally unavailable |
| PF18 | FULL* | Omicron - NL63 inactive | cond. | +4.1 ✓ (2/2) | – | – | – | +3.7 (2/2) | structurally unavailable |
| PF18 | FULL* | Omicron - NL63 inactive | uncond. | +0.8 ✓ (2/2) | – | – | – | +0.7 (2/2) | structurally unavailable |
| PF28 | FULL* | Omicron - NL63 active | cond. | +3.7 ✓ (2/2) | – | – | -0.9 (2/2) | +2.8 (2/2) | contradicted |
| PF28 | FULL* | Omicron - NL63 active | uncond. | +0.7 ✓ (2/2) | – | – | +0.1 (2/2) | +0.5 (2/2) | partially supported |
| PF25 | S24 | Omicron - Wuhan | global | +2.9 ✓ (2/2) | – | – | – | +1.3 (2/1) | structurally unavailable |
| PF26 | S24 | NL63 inactive - Wuhan | cond. | +6.6 ✓ (2/2) | +8.9 ✓ (2/2) | – | – | +4.8 (2/1) | replicated |
| PF26 | S24 | NL63 inactive - Wuhan | uncond. | +0.8 ✓ (2/2) | -0.8 ✓ (2/2) | – | – | +0.6 (2/1) | contradicted |
| PF32 | S24 | Wuhan - NL63 active | cond. | +3.4 ✓ (2/2) | +11.9 ✓† (2/1) | – | – | +3.2 (1/2) | partially supported |
| PF32 | S24 | Wuhan - NL63 active | uncond. | +1.2 ✓ (2/2) | +3.6 ✓† (2/1) | – | – | +0.7 (1/2) | partially supported |
| PF33 | FULL* | Wuhan - NL63 active | cond. | +2.1 (2/2) | +8.2 ✓† (2/1) | +3.7 (3/2) | – | +0.7 (1/2) | partially supported |
| PF33 | FULL* | Wuhan - NL63 active | uncond. | +1.0 ✓ (2/2) | +2.5 ✓† (2/1) | +1.3 ✓ (3/2) | – | +0.3 (1/2) | replicated |

Reading the table:
- **Replicated:** PF11, PF10 (conditional), PF06 and PF26 (conditional) — all NL63-inactive > Wuhan on Calu-3 D1 *and* D2 (PF10 and PF11 also on LLC); PF07 — Wuhan > NL63-inactive on D1 and D2. Unconditional PF08 and PF33 (Wuhan > NL63) are also replicated, but the *unconditional* enrichment of multi-state phenotypes largely follows the multi-state fraction (§4); the *conditional* contrast (composition among multi-state trajectories) is the more informative one.
- **Partially supported:** PF20 (conditional; D2 not separated), PF12, PF30, PF32, PF33 (conditional) and PF07 vs NL63-active — in each case the D2 NL63-active comparator is a single well (or separation is lost on another population), so they do not meet the replicated criterion; PF09 (D2 rests on one active observation).
- **Contradicted:** PF01 (rapid-free; sign reverses between days), PF08 conditional (reverses on D2), the *unconditional* PF10 / PF20 / PF26 contrasts (reverse on D2 as Wuhan has more multi-state trajectories), and PF28 Omicron − active on D2 S20 (an acquisition-different population).
- **Structurally unavailable:** PF03, PF13 and PF25 (S24-fitted models; Omicron is absent from every other S24 population) and PF18 (comparator absent elsewhere). PF03 *does* replicate for the pair inactive − Wuhan (+18.3 pp D1, +7.5 pp D2, both separated; `t1_pairwise_contrasts_all.csv`) — the table shows the catalogue's own pair. A frozen projection that would remove the structural gap was considered and **omitted** (§8, Task 6).

### 3.3 Day stability (D1 → D2, Calu-3 S24)

Median absolute change in catalogue-representative prevalence between D1 and D2 over 31 non-noise families (HDBSCAN noise representatives excluded):

| Analysis | Condition | Families | Median |D1→D2| (cond., pp) | Median |D1→D2| (uncond., pp) |
|---|---|---|---|---|
| global | NL63_inactive | 11 | 0.38 | 0.38 |
| global | Wuhan | 11 | 2.16 | 2.16 |
| multi_state | NL63_inactive | 20 | 1.91 | 0.36 |
| multi_state | Wuhan | 20 | 3.64 | 1.61 |

The external review's numbers (2.16 vs 0.38 pp; 3.64 vs 1.91 pp) are reproduced exactly. Wuhan changes more than NL63-inactive in 91 % (global) and 90 % (multi-state, unconditional) of paired families. This says Wuhan is *less stable across days* — it does not say why (§6.1).

---

## 4. Duration-controlled temporal complexity (Task 2)

**Why this matters.** A particle observed for longer has more opportunity to switch state. Observation duration differs strongly between conditions (median: D1 NL63-active 0.88 s, inactive 1.19 s, Omicron 1.48 s, Wuhan 1.36 s; D2 Wuhan 2.22 s vs inactive 1.00 s; LLC Wuhan 1.88 s vs 0.88 s; fraction ≥ 2 s: D2 Wuhan 0.56 vs 0.18; LLC 0.47 vs 0.24/0.25), and the multi-state fraction rises steeply with duration in every condition. **Verified:** all ten pooled multi-state fractions quoted in the external review reproduce from the eligible-population metadata within 0.005 pp (e.g., D1 Wuhan 17.081 %, NL63-active 9.191 %; D2 Wuhan 29.960 %, inactive 9.848 %; LLC Wuhan 23.356 %, active 7.186 %, inactive 6.603 %). Equal-well values (the primary summary) differ from these pooled values (e.g., D1 Wuhan 20.1 %, D2 Wuhan 30.3 %, LLC Wuhan 23.9 %).

Method: per-well multi-state fraction, switching rate, distinct states, transitions, and the fraction of trajectories with ≥ 1 transition toward/away from immobility, computed overall, within observation-duration strata, **direct-standardised** to a common duration distribution (only strata supported by every well of the compared pair; the excluded fraction is reported), and on the **first 1 s / 2 s** of sufficiently long trajectories from the existing segments (no DC-MSS rerun, no interpolation).

**Multi-state fraction, equal-well contrast (pp; ✓ = complete separation):**

| Population | Contrast | Wells | Raw | Duration-standardised | Strata used | First 1 s | First 2 s |
|---|---|---|---|---|---|---|---|
| Calu-3 D1 S24 | Wuhan − NL63 active | 2/2 | +10.98 | +1.81 | 0.5-1 s;1-2 s;2-5 s;>=5 s | +0.55 | -2.98 |
| Calu-3 D1 S24 | Wuhan − NL63 inactive | 2/2 | +7.56 | +3.17 | 0.5-1 s;1-2 s;2-5 s;>=5 s | +2.31 | +4.57 |
| Calu-3 D1 S24 | Omicron − NL63 active | 2/2 | +8.91 | +1.15 | 0.5-1 s;1-2 s;2-5 s;>=5 s | +0.98 | -2.38 |
| Calu-3 D1 S24 | Omicron − NL63 inactive | 2/2 | +5.49 | +2.97 | 0.5-1 s;1-2 s;2-5 s;>=5 s | +2.75 | +5.17 |
| Calu-3 D1 S24 | Wuhan − Omicron | 2/2 | +2.07 | +0.32 | 0.5-1 s;1-2 s;2-5 s;>=5 s | -0.44 | -0.60 |
| Calu-3 D2 S24 | Wuhan − NL63 active | 2/1 | +19.99 | +5.50 | 1-2 s;2-5 s | +3.40 | -1.96 |
| Calu-3 D2 S24 | Wuhan − NL63 inactive | 2/2 | +20.79 | +8.17 | 1-2 s;2-5 s;>=5 s | +1.37 | +3.96 |
| LLC D1 S20 t0 | Wuhan − NL63 active | 3/2 | +16.41 | +11.02 | 0.5-1 s;1-2 s;2-5 s;>=5 s | +5.33 | +9.88 |
| LLC D1 S20 t0 | Wuhan − NL63 inactive | 3/2 | +17.24 | +11.89 | 0.5-1 s;1-2 s;2-5 s;>=5 s | +5.31 | +12.13 |

**By observation-duration stratum, Wuhan − NL63-inactive:**

| Population | Observation duration | Wuhan % | NL63 inactive % | Diff (pp) | Wells |
|---|---|---|---|---|---|
| Calu-3 D1 S24 | <0.5 s | 0.0 | 0.0 | +0.00 | 1/1 |
| Calu-3 D1 S24 | 0.5-1 s | 2.5 | 1.1 | +1.34 | 2/2 |
| Calu-3 D1 S24 | 1-2 s | 17.0 | 13.5 | +3.54 ✓ | 2/2 |
| Calu-3 D1 S24 | 2-5 s | 31.0 | 25.6 | +5.42 ✓ | 2/2 |
| Calu-3 D1 S24 | >=5 s | 41.4 | 37.5 | +3.93 | 2/2 |
| Calu-3 D2 S24 | 0.5-1 s | 1.2 | 0.2 | +0.99 ✓ | 1/2 |
| Calu-3 D2 S24 | 1-2 s | 19.8 | 15.5 | +4.33 ✓ | 2/2 |
| Calu-3 D2 S24 | 2-5 s | 31.2 | 24.0 | +7.20 ✓ | 2/2 |
| Calu-3 D2 S24 | >=5 s | 49.6 | 31.3 | +18.35 ✓ | 2/2 |
| LLC D1 S20 t0 | <0.5 s | 0.0 | 0.0 | +0.00 | 2/2 |
| LLC D1 S20 t0 | 0.5-1 s | 8.3 | 2.1 | +6.12 ✓ | 3/2 |
| LLC D1 S20 t0 | 1-2 s | 19.9 | 13.2 | +6.62 ✓ | 3/2 |
| LLC D1 S20 t0 | 2-5 s | 31.6 | 13.0 | +18.59 ✓ | 3/2 |
| LLC D1 S20 t0 | >=5 s | 31.8 | 12.6 | +19.21 ✓ | 3/2 |

**Findings.**
- **D1:** the Wuhan/Omicron excess over NL63-*active* is almost entirely duration-driven (10.98 → 1.81 pp and 8.91 → 1.15 pp; separation lost). Against NL63-*inactive* a small component remains (7.56 → 3.17 and 5.49 → 2.97 pp; separated). Wuhan and Omicron do not differ (0.32 pp).
- **D2 and LLC:** a duration-independent component persists — roughly half of the raw difference — with the excess *growing with duration* (e.g., LLC: +6 pp at 0.5–2 s, +19 pp at ≥ 2 s). On LLC it is separated in every stratum and in the first-1 s window (+5.3 pp vs both NL63 conditions).
- **Caveats that matter:** (i) duration restriction can select different sub-populations (long-lived tracks may be a different class of particle, not the same particles seen longer); (ii) on D2, NL63-active is a single well, and standardisation against it is possible only in the 1–2 s and 2–5 s strata, leaving out 27 % of Wuhan and 43 % of active trajectories (against NL63-inactive: 3 % of Wuhan, 49 % of inactive), so the D2 active comparison is weakly supported and the D2 inactive comparison rests on a subset of the inactive data; (iii) the fixed-window contrasts on D1 and D2 are small and sometimes change sign (e.g., D2 Wuhan − active +3.4 pp at 1 s, −2.0 pp at 2 s, with 159/59 active trajectories); (iv) switching *rate*, transitions and "toward/away from immobility" show the same pattern (`t2_*` tables) and were not used to rescue a weak multi-state result.
- **Interpretation.** SARS-CoV-2 trajectories on Calu-3 D2 and LLC-MK2 contain more state changes at matched observation time than NL63. Whether that reflects more dynamic surface interactions, different particle properties, or tracking behaviour cannot be decided from trajectories alone (§7).

---

## 5. Descriptor and phenotype sensitivity (Task 3)

### 5.1 What earlier reliability experiments established (not repeated)

| experiment | scale | result | status | source |
|---|---|---|---|---|
| artificial gaps | 172 gap-free reference windows; 13,760 trials; 0 errors | duration preserved; D from gap-aware estimator reproducible | demonstrated | feature_development_and_reliability_report s.11 |
| shortening to 20-200 detections | 46 references >=100 detections (45 >=200); 4,540 trials | apparent D biased downward; median relative error up to 23.9% at 20 detections | demonstrated (bias, not invariance) | s.12 |
| temporal down-sampling x2 | 263 windows, 248 trajectories, 2,367 comparisons | common-lag D median error 2.92% (RMSE/IQR 0.039); gap-aware DC-MSS D 31.1% (0.188); D_app_lag1 21.6% (0.360) | demonstrated for common-lag D | s.13 |
| descriptor RMSE/IQR (down-sampling) | see above | radius_gyration 0.016; interpolated_msd_100ms (=> D_effective_100ms) 0.043; alpha 0.092; asymmetry 0.203; displacement autocorr 0.238; step_cv_robust 0.768; half_mobility_change 0.881 | ranked | s.13/15 |
| F2 DC-MSS state-based descriptors (159) | NOT perturbation-tested (needs a DC-MSS re-run) | state occupancy, multi-state, switching, transitions, dwell times | UNTESTED | s.15 |
| directed motion at long lengths | zero eligible long directed references | cannot be assessed | untestable here | s.12 |
| supplied segment D | per-frame units; compresses gaps (gap-aware reproduction 55.15% vs 98.81% compressed; 44.64% of segments contain gaps) | segment D is not directly a physical D(um2/s) | caveat | s.8 |

**Robustness that is demonstrated:** `D_effective_100ms` (interpolated MSD at 100 ms), radius of gyration and, less so, α. **Robustness that is not demonstrated:** every DC-MSS state-based descriptor (occupancy, multi-state, switching, transitions, dwell times) — it would require re-running DC-MSS on perturbed data. The checks below therefore test **robustness to population selection and to the state-relabelling step**, not to DC-MSS itself.

### 5.2 Frozen-label population-selection filters

Cluster labels are *frozen*. Only the set of trajectories entering the comparison changes (minimum positions 40/60, minimum observation 1 s/2 s, maximum gap fraction 0.10/0.05, and a combined filter), with denominators recomputed after filtering and a minimum of 10 trajectories per well. **This measures whether a contrast depends on which trajectories are included; it does not show that refitting the clustering on the filtered data would recover the same clusters.** Filters remove very different fractions by condition — which is itself a selection effect:

| Population | Condition | n_spots ≥ 60 | duration ≥ 2 s | gap ≤ 0.05 | combined |
|---|---|---|---|---|---|
| Calu-3 D1 S24 | NL63_active | 22% | 14% | 46% | 32% |
| Calu-3 D1 S24 | NL63_inactive | 35% | 23% | 47% | 47% |
| Calu-3 D1 S24 | Omicron | 49% | 32% | 53% | 60% |
| Calu-3 D1 S24 | Wuhan | 46% | 32% | 65% | 61% |
| Calu-3 D2 S24 | NL63_active | 33% | 23% | 45% | 40% |
| Calu-3 D2 S24 | NL63_inactive | 27% | 18% | 43% | 36% |
| Calu-3 D2 S24 | Wuhan | 77% | 56% | 64% | 86% |
| LLC D1 S20 t0 | NL63_active | 36% | 24% | 48% | 31% |
| LLC D1 S20 t0 | NL63_inactive | 36% | 25% | 44% | 30% |
| LLC D1 S20 t0 | Wuhan | 76% | 47% | 77% | 79% |

Headline contrasts under the seven filters (ratio = filtered difference ÷ original difference; ✓ = original complete separation):

| Contrast | Population | Original | Sign kept (of 7 filters) | Separation kept | Ratio to original (min–max) | Wells a/b (min) |
|---|---|---|---|---|---|---|
| PF07 prevalence, Wuhan-inactive | Calu-3 D1 S24 | +3.27 pp ✓ | 7/7 | 7/7 | 1.01 – 1.70 | 2/2 |
| PF07 prevalence, Wuhan-inactive | Calu-3 D2 S24 | +8.09 pp ✓ | 7/7 | 7/7 | 0.90 – 1.48 | 2/2 |
| PF09 cond. prevalence, active-inactive | Calu-3 D1 S24 | +2.75 pp ✓ | 7/7 | 5/7 | 0.35 – 1.04 | 2/2 |
| PF09 cond. prevalence, active-inactive | Calu-3 D2 S24 | +2.10 pp ✓ | 5/7 | 5/7 | -0.14 – 2.20 | 1/2 |
| PF10 cond. prevalence, inactive-Wuhan | Calu-3 D1 S24 | +21.11 pp ✓ | 7/7 | 7/7 | 0.89 – 1.37 | 2/2 |
| PF10 cond. prevalence, inactive-Wuhan | Calu-3 D2 S24 | +9.26 pp ✓ | 7/7 | 7/7 | 0.79 – 1.69 | 2/2 |
| PF10 cond. prevalence, inactive-Wuhan | LLC D1 S20 t0 | +14.00 pp ✓ | 7/7 | 7/7 | 0.47 – 0.99 | 2/3 |
| PF10 uncond. prevalence, inactive-Wuhan | Calu-3 D1 S24 | +2.08 pp ✓ | 7/7 | 7/7 | 1.04 – 4.04 | 2/2 |
| PF10 uncond. prevalence, inactive-Wuhan | Calu-3 D2 S24 | -3.42 pp ✓ | 4/7 | 2/7 | -0.35 – 1.17 | 2/2 |
| PF10 uncond. prevalence, inactive-Wuhan | LLC D1 S20 t0 | -2.16 pp | 6/7 | 0/7 | -0.02 – 1.14 | 2/3 |
| PF11 prevalence, inactive-Wuhan | Calu-3 D1 S24 | +12.66 pp ✓ | 7/7 | 7/7 | 0.96 – 1.46 | 2/2 |
| PF11 prevalence, inactive-Wuhan | Calu-3 D2 S24 | +6.76 pp ✓ | 7/7 | 7/7 | 1.22 – 1.91 | 2/2 |
| PF11 prevalence, inactive-Wuhan | LLC D1 S20 t0 | +11.92 pp ✓ | 7/7 | 7/7 | 0.64 – 1.17 | 2/3 |
| PF25 prevalence, Omicron-Wuhan | Calu-3 D1 S24 | +2.86 pp ✓ | 7/7 | 6/7 | 0.36 – 0.83 | 2/2 |
| immobile occupancy, inactive-Wuhan | Calu-3 D1 S24 | +9.88 pp ✓ | 7/7 | 7/7 | 0.92 – 2.61 | 2/2 |
| immobile occupancy, inactive-Wuhan | Calu-3 D2 S24 | -4.50 pp | 2/7 | 4/7 | -2.22 – 1.25 | 2/2 |
| immobile occupancy, inactive-Wuhan | LLC D1 S20 t0 | +18.30 pp ✓ | 7/7 | 5/7 | 0.24 – 2.06 | 2/3 |
| log10 D_effective_100ms, inactive-Wuhan | Calu-3 D1 S24 | +0.10 | 5/7 | 1/7 | -4.92 – 1.06 | 2/2 |
| log10 D_effective_100ms, inactive-Wuhan | Calu-3 D2 S24 | +0.25 ✓ | 5/7 | 5/7 | -0.28 – 1.23 | 2/2 |
| log10 D_effective_100ms, inactive-Wuhan | LLC D1 S20 t0 | -0.42 ✓ | 7/7 | 5/7 | 0.19 – 2.75 | 2/3 |
| multi-state fraction, Wuhan-active | Calu-3 D1 S24 | +10.98 pp ✓ | 7/7 | 7/7 | 0.21 – 1.10 | 2/2 |
| multi-state fraction, Wuhan-active | Calu-3 D2 S24 | +19.99 pp ✓ | 7/7 | 7/7 | 0.51 – 1.02 | 2/1 |
| multi-state fraction, Wuhan-active | LLC D1 S20 t0 | +16.41 pp ✓ | 7/7 | 7/7 | 0.60 – 1.02 | 3/2 |
| multi-state fraction, Wuhan-inactive | Calu-3 D1 S24 | +7.56 pp ✓ | 7/7 | 6/7 | 0.49 – 0.90 | 2/2 |
| multi-state fraction, Wuhan-inactive | Calu-3 D2 S24 | +20.79 pp ✓ | 7/7 | 7/7 | 0.50 – 1.08 | 2/2 |
| multi-state fraction, Wuhan-inactive | LLC D1 S20 t0 | +17.24 pp ✓ | 7/7 | 7/7 | 0.63 – 1.10 | 3/2 |
| switching rate, Wuhan-inactive | Calu-3 D1 S24 | +0.03 ✓ | 7/7 | 6/7 | 0.51 – 0.91 | 2/2 |
| switching rate, Wuhan-inactive | Calu-3 D2 S24 | +0.07 ✓ | 7/7 | 6/7 | 0.08 – 0.90 | 2/2 |
| switching rate, Wuhan-inactive | LLC D1 S20 t0 | +0.08 ✓ | 7/7 | 7/7 | 0.60 – 0.89 | 3/2 |

**Findings.**
- **Robust (sign kept 7/7 and separation kept 7/7):** PF11 (all three populations), PF10 conditional (all three), PF07 (D1, D2).
- **Sign robust but magnitude and separation shrink:** multi-state fraction and switching rate (ratio 0.21–1.10 and 0.08–0.91; strongest attenuation with the ≥ 2 s filter and vs NL63-active, consistent with §4); PF25 (ratio 0.36–0.83, separation lost in 1/7).
- **Not robust:** unconditional PF10 on D2 and LLC (sign reverses under several filters; LLC never separated); **D_effective_100ms** on D1 (original contrast 0.10 log₁₀ units, not separated; sign kept 5/7) — despite the descriptor's demonstrated *measurement* reliability, the *between-condition difference* on D1 is not larger than the well spread; **immobile occupancy** on D2 (sign flips under 5/7 filters; the original is also not separated); PF09 on D2 (single active well).

### 5.3 State-definition sensitivity (segment-level; DC-MSS not rerun)

Immobile occupancy, multi-state fraction, switching rate and toward/away-from-immobile transitions were **recomputed directly from the 163,849 existing segments** under (i) the original DC-MSS classes, (ii) the final reclassified classes, and (iii) the confined→immobile reclassification threshold scaled ×0.5, ×0.75, ×1.5, ×2. The organisers' threshold is not a single constant (boundaries vary 0.0012–0.0102 in per-frame D units across 274 movies), so it was **inferred per movie** as the geometric midpoint between the largest reclassified and the smallest kept confined segment D (clean boundary in 251/274 movies; the other 23 are left at their final labels when scaling). Sanity check — the final-class recomputation reproduces the stored features exactly:

| n_trajectories | immobile_occupancy_max_abs_diff | immobile_occupancy_corr | multistate_agreement | switching_rate_corr | switching_rate_max_abs_diff | toward_immobile_agreement |
|---|---|---|---|---|---|---|
| 77184 | 0.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |

Differences by state definition (pp unless "per s"):

| Contrast | Pop. | DC-MSS original classes | final classes | threshold x0.5 | threshold x0.75 | threshold x1.5 | threshold x2 |
|---|---|---|---|---|---|---|---|
| away-from-immobile (any), Wuhan-inactive | D1 | +1.31 | +0.05 | -0.27 | +0.09 | +0.16 | +0.24 |
| away-from-immobile (any), Wuhan-inactive | D2 | +14.78 | +8.14 | +9.12 | +8.41 | +7.88 | +7.58 |
| away-from-immobile (any), Wuhan-inactive | LLC | +10.95 | +5.60 | +5.66 | +5.56 | +5.63 | +5.62 |
| immobile occupancy, inactive-Wuhan | D1 | +10.03 | +9.88 | +9.09 | +9.65 | +10.37 | +10.97 |
| immobile occupancy, inactive-Wuhan | D2 | +1.86 | -4.50 | -3.62 | -4.07 | -5.16 | -5.33 |
| immobile occupancy, inactive-Wuhan | LLC | +20.70 | +18.30 | +18.36 | +18.61 | +17.97 | +17.97 |
| multi-state fraction, Wuhan-active | D1 | +14.05 | +10.98 | +10.96 | +10.99 | +10.85 | +10.72 |
| multi-state fraction, Wuhan-active | D2 | +25.57 | +19.99 | +21.05 | +20.42 | +19.23 | +18.68 |
| multi-state fraction, Wuhan-active | LLC | +22.17 | +16.41 | +16.60 | +16.60 | +16.12 | +15.85 |
| multi-state fraction, Wuhan-inactive | D1 | +8.14 | +7.56 | +6.99 | +7.38 | +7.90 | +8.21 |
| multi-state fraction, Wuhan-inactive | D2 | +27.36 | +20.79 | +21.97 | +21.19 | +20.32 | +19.96 |
| multi-state fraction, Wuhan-inactive | LLC | +21.95 | +17.24 | +17.54 | +17.37 | +16.88 | +16.66 |
| switching rate, Wuhan-inactive | D1 | +0.032 | +0.031 | +0.030 | +0.031 | +0.032 | +0.034 |
| switching rate, Wuhan-inactive | D2 | +0.084 | +0.067 | +0.070 | +0.068 | +0.067 | +0.066 |
| switching rate, Wuhan-inactive | LLC | +0.088 | +0.077 | +0.077 | +0.077 | +0.075 | +0.075 |
| toward-immobile (any), Wuhan-inactive | D1 | +0.98 | -0.28 | -0.47 | -0.40 | -0.04 | +0.23 |
| toward-immobile (any), Wuhan-inactive | D2 | +14.40 | +7.56 | +8.68 | +7.92 | +7.21 | +6.97 |
| toward-immobile (any), Wuhan-inactive | LLC | +11.52 | +6.48 | +6.45 | +6.50 | +6.45 | +6.58 |

**Findings.** Scaling the inferred threshold by ×0.5–×2 changes only 0.5–1.6 % of segments (895–2,611 of 163,849) and moves the multi-state and switching contrasts by ≤ ~9 % (immobile occupancy on D2 by up to ~20 %; contrasts with a near-zero reference, i.e. D1 toward/away-from-immobile, are masked in Fig. 2B and are unstable). By contrast, **the reclassification itself is influential**: 34,386 segments (21 %) differ between original DC-MSS and final classes; without it the multi-state excess is 8–35 % larger, the D2 immobile-occupancy contrast changes sign (+1.86 vs −4.50 pp), and the D1 toward-immobile contrast flips sign. The conclusions in §4 do not depend on the exact threshold, but they do depend on having applied the immobility reclassification at all. Because the threshold is *inferred* from where reclassified and retained segments separate, **this is a robustness check of the reclassified labels, not a validation of the threshold**.

---

## 6. Variant and cell-line comparisons

### 6.1 The Wuhan D1/D2 day effect and detected-particle density (Task 4)

Detected-particle density (detections per frame per 1000 µm², from the existing per-movie summaries; the older t2 table divides by "frames with detection", the t10 table by all movie frames; they agree for 29 of the 31 movies present in both, and the whole-movie definition is used throughout; no spot file was rescanned) is **not a virus concentration**: it depends on labelling, detection settings, focus and on how many particles are bound, mobile or out of focus.

| Day/setting/window | Condition | Well | Movies | Traj. | Detections/frame/1000 µm² median [range] | Tracks per 1000 detections | Median duration (s) | Multi-state frac. | PF11 prev. |
|---|---|---|---|---|---|---|---|---|---|
| D1/S24/30min | Wuhan | Calu3_D1_W1 | 4 | 643 | 0.99 [0.64–1.76] | 3.574 | 2.174 | 0.257 | 0.003 |
| D1/S24/t0 | NL63_inactive | Calu3_D1_W3 | 10 | 1694 | 0.26 [0.14–0.61] | 14.27 | 1.003 | 0.098 | 0.04 |
| D1/S24/t0 | NL63_inactive | Calu3_D1_W4 | 10 | 1704 | 0.57 [0.36–1.16] | 7.243 | 1.379 | 0.129 | 0.164 |
| D1/S24/t0 | Wuhan | Calu3_D1_W2 | 5 | 1892 | 1.17 [0.64–1.82] | 6.578 | 1.075 | 0.142 | 0.022 |
| D1/S33/t0 | Wuhan | Calu3_D1_W1 | 6 | 1992 | 1.00 [0.73–1.48] | 4.638 | 2.102 | 0.183 | 0.024 |
| D1/S33/t0 | Wuhan | Calu3_D1_W2 | 5 | 2650 | 1.98 [0.07–2.23] | 9.268 | 1.357 | 0.112 | 0.068 |
| D2/S24/30min | Wuhan | Calu3_D2_W1 | 4 | 1352 | 3.74 [2.19–6.29] | 1.713 | 3.034 | 0.334 | 0.059 |
| D2/S24/t0 | NL63_inactive | Calu3_D2_W3 | 10 | 2227 | 0.33 [0.19–0.80] | 15.13 | 1.015 | 0.099 | 0.112 |
| D2/S24/t0 | NL63_inactive | Calu3_D2_W4 | 10 | 1736 | 0.27 [0.10–0.47] | 16.398 | 0.854 | 0.094 | 0.126 |
| D2/S24/t0 | Wuhan | Calu3_D2_W1 | 10 | 3852 | 2.16 [0.06–4.55] | 4.243 | 1.989 | 0.277 | 0.037 |
| D2/S24/t0 | Wuhan | Calu3_D2_W2 | 10 | 2800 | 2.05 [0.32–5.75] | 3.045 | 2.276 | 0.311 | 0.048 |

Wuhan S24 t0 exists only as **D1 W2** (5 movies) and **D2 W1/W2** (20 movies); D1 W1 is S33 at t0. D2 Wuhan is ≈ 1.8–2× denser than D1 W2 and ≈ 7× denser than NL63-inactive. LLC-MK2 has no density summary (not analysed).

Movie-level Spearman ρ between density and descriptors (descriptive; movies in a well are not independent):

| outcome | NL63 inactive S24 t0 | Wuhan S24 t0 | Wuhan S24 t0, D2 only | all S24 t0 movies, all conditions |
|---|---|---|---|---|
| PF07_prevalence | 0.4 | 0.64 | 0.64 | 0.64 |
| PF10_cond | 0.18 | 0.45 | 0.37 | -0.12 |
| PF11_prevalence | 0.36 | 0.46 | 0.36 | -0.06 |
| mean_free_occupancy | -0.37 | -0.41 | -0.38 | -0.18 |
| mean_gap_fraction | -0.25 | -0.59 | -0.8 | -0.55 |
| mean_immobile_occupancy | 0.4 | 0.51 | 0.51 | 0.2 |
| median_duration_s | 0.46 | 0.78 | 0.79 | 0.63 |
| median_log10_Deff | -0.42 | -0.52 | -0.49 | -0.35 |
| multistate_fraction | 0.37 | 0.71 | 0.71 | 0.59 |
| tracks_per_1000_detections | -0.57 | -0.84 | -0.86 | -0.75 |

(The last column pools all conditions and is confounded by condition; it is shown for completeness and not interpreted.) Within Wuhan (and, more weakly, within NL63-inactive) higher density goes with longer tracks (ρ ≈ +0.8 within D2), fewer tracks per 1000 detections (−0.86; see the next paragraph — this one is not independent of track length), fewer gaps, higher multi-state fraction (+0.71), and higher PF07 (+0.64).

**The tracks-per-1000-detections column is not independent evidence about tracking quality.** It is n_tracks ÷ n_detections × 1000, i.e. 1000 ÷ the mean number of detections per track. When the same detections feed both quantities, longer tracks lower the ratio *by construction*, so its correlation with duration (and with density, if density goes with duration) follows from arithmetic and cannot by itself show that tracks were wrongly linked. Two explanations for "denser movies have longer tracks and more state changes" remain open, and both may contribute: (i) **technical** — density-dependent tracking behaviour changes the reconstructed trajectories (e.g., longer or merged tracks, spurious state changes); (ii) **biological** — particles stay observable longer because of different interactions with the cellular environment, which also raises the number of particles detected. These data cannot separate them. A discriminating test would need new work that was out of scope here (e.g., randomly thinning detections in dense movies to a matched density and re-linking, or comparing tracks at matched density *and* matched condition).

Similar-density comparison — restricted to the density range shared by D1 W2 and D2 (0.64–1.82 detections/frame/1000 µm²; 5 vs 7 movies):

| Subset | Outcome (movie medians) | D1 W2 movies | D2 movies | D1 median | D2 median | D2 − D1 | D1 range | D2 range |
|---|---|---|---|---|---|---|---|---|
| all movies | multistate_fraction | 5 | 20 | 0.142 | 0.299 | 0.156 | 0.063-0.186 | 0.153-0.393 |
| all movies | median_duration_s | 5 | 20 | 1.075 | 2.126 | 1.051 | 0.908-1.410 | 0.693-11.336 |
| all movies | mean_free_occupancy | 5 | 20 | 0.752 | 0.61 | -0.142 | 0.736-0.778 | 0.240-0.789 |
| all movies | mean_immobile_occupancy | 5 | 20 | 0.064 | 0.146 | 0.082 | 0.052-0.128 | 0.070-0.569 |
| all movies | PF11_prevalence | 5 | 20 | 0.022 | 0.04 | 0.018 | 0.003-0.042 | 0.000-0.153 |
| all movies | PF10_cond | 5 | 19 | 0.077 | 0.161 | 0.084 | 0.000-0.125 | 0.023-0.400 |
| all movies | PF07_prevalence | 5 | 20 | 0.024 | 0.069 | 0.046 | 0.003-0.040 | 0.005-0.326 |
| all movies | tracks_per_1000_detections | 5 | 20 | 6.578 | 3.365 | -3.213 | 4.106-10.543 | 0.932-43.207 |
| density-overlap range | multistate_fraction | 5 | 7 | 0.142 | 0.254 | 0.111 | 0.063-0.186 | 0.153-0.330 |
| density-overlap range | median_duration_s | 5 | 7 | 1.075 | 1.863 | 0.788 | 0.908-1.410 | 1.218-2.604 |
| density-overlap range | mean_free_occupancy | 5 | 7 | 0.752 | 0.649 | -0.103 | 0.736-0.778 | 0.391-0.759 |
| density-overlap range | mean_immobile_occupancy | 5 | 7 | 0.064 | 0.117 | 0.053 | 0.052-0.128 | 0.090-0.392 |
| density-overlap range | PF11_prevalence | 5 | 7 | 0.022 | 0.039 | 0.017 | 0.003-0.042 | 0.026-0.106 |
| density-overlap range | PF10_cond | 5 | 7 | 0.077 | 0.127 | 0.051 | 0.000-0.125 | 0.074-0.400 |
| density-overlap range | PF07_prevalence | 5 | 7 | 0.024 | 0.057 | 0.034 | 0.003-0.040 | 0.005-0.071 |
| density-overlap range | tracks_per_1000_detections | 5 | 7 | 6.578 | 4.724 | -1.854 | 4.106-10.543 | 3.073-11.707 |

In the overlap subset the D1/D2 difference **shrinks but persists** (multi-state 14.2 % vs 25.4 %, duration 1.08 s vs 1.86 s, PF07 2.4 % vs 5.7 %, PF11 2.2 % vs 3.9 %; D2 W1 and W2 agree in sign). **Do not read this as density causing, or not causing, the day effect:** the overlap subset is small (D1 is one well), density is a post-hoc covariate, and day, sample preparation and acquisition session cannot be separated.

### 6.2 NL63-active across cell lines (Task 5)

Calu-3 (D2, S20) vs LLC-MK2 (D1, S20); two wells each; FULL-model labels (not held-out). The catalogue's cross-cell population pooled acquisition windows; here it is restricted to **t0** and to **duration strata** (<1 s, 1–2 s, ≥ 2 s) and direct-standardised to the pooled multi-state duration distribution.

**Conditional prevalence among multi-state trajectories, t0 only:**

| Family | Duration stratum (t0) | Calu-3 D2 % | LLC D1 % | Calu-3 − LLC (pp) | Phenotype traj. (Calu/LLC) | Wells Calu-3 % | Wells LLC % |
|---|---|---|---|---|---|---|---|
| PF10 | all durations | 32.38 | 21.95 | +10.42 ✓ | 185/75 | 35.83;28.93 | 28.57;15.33 |
| PF10 | <1 s | 26.70 | 18.23 | +8.48 | 13/9 | 40.91;12.50 | 25.93;10.53 |
| PF10 | 1-2 s | 30.27 | 26.14 | +4.13 | 75/30 | 33.10;27.45 | 34.55;17.74 |
| PF10 | >=2 s | 36.38 | 20.25 | +16.14 ✓ | 97/36 | 37.58;35.19 | 26.00;14.49 |
| PF10 | standardised | 32.84 | 22.40 | +10.44 ✓ | 185/75 | 36.14;29.53 | 29.44;15.36 |
| PF30 | all durations | 2.70 | 11.04 | -8.35 ✓ | 16/37 | 3.74;1.65 | 12.09;10.00 |
| PF30 | <1 s | 0.00 | 0.00 | +0.00 | 0/0 | 0.00;0.00 | 0.00;0.00 |
| PF30 | 1-2 s | 0.00 | 3.53 | -3.53 ✓ | 0/4 | 0.00;0.00 | 5.45;1.61 |
| PF30 | >=2 s | 5.67 | 19.64 | -13.97 ✓ | 16/33 | 7.64;3.70 | 19.00;20.29 |
| PF30 | standardised | 2.75 | 10.95 | -8.20 ✓ | 16/37 | 3.71;1.80 | 11.41;10.49 |
| PF33 | all durations | 5.80 | 1.61 | +4.19 ✓ | 33/5 | 6.23;5.37 | 0.55;2.67 |
| PF33 | <1 s | 0.00 | 0.00 | +0.00 | 0/0 | 0.00;0.00 | 0.00;0.00 |
| PF33 | 1-2 s | 3.09 | 1.72 | +1.38 ✓ | 8/2 | 4.23;1.96 | 1.82;1.61 |
| PF33 | >=2 s | 9.55 | 2.17 | +7.38 ✓ | 25/3 | 8.92;10.19 | 0.00;4.35 |
| PF33 | standardised | 5.88 | 1.75 | +4.13 ✓ | 33/5 | 6.03;5.73 | 0.73;2.76 |
| PF18 | all durations | 5.38 | 8.18 | -2.79 ✓ | 30/27 | 4.98;5.79 | 7.69;8.67 |
| PF18 | <1 s | 1.56 | 2.63 | -1.07 | 1/1 | 0.00;3.12 | 0.00;5.26 |
| PF18 | 1-2 s | 5.41 | 3.53 | +1.87 | 13/4 | 4.93;5.88 | 5.45;1.61 |
| PF18 | >=2 s | 6.11 | 13.47 | -7.36 ✓ | 16/22 | 5.73;6.48 | 11.00;15.94 |
| PF18 | standardised | 5.32 | 8.25 | -2.94 ✓ | 30/27 | 4.77;5.86 | 7.53;8.97 |

**Unconditional (share of all trajectories), t0:**

| Family | Calu-3 % | LLC % | Diff (pp) |
|---|---|---|---|
| PF10 | 4.13 | 1.75 | +2.38 ✓ |
| PF30 | 0.35 | 0.84 | -0.49 ✓ |
| PF33 | 0.74 | 0.10 | +0.64 ✓ |
| PF18 | 0.68 | 0.60 | +0.08 |

**Persistence of the catalogue contrasts** (checks = t0 restriction, three duration strata, standardised; adequate = ≥ 2 wells per cell line; the <1 s stratum contains no PF30/PF33 trajectories and is uninformative):

| Family | Catalogue diff (pp; all windows) | Catalogue separation | Adequate checks | Same sign | Same sign + separated | t0 diff (pp) | t0 separated | t0 uncond. diff (pp) |
|---|---|---|---|---|---|---|---|---|
| PF10 | 12.25 | True | 9 | 9 | 5 | 10.42 | True | 2.38 |
| PF30 | -11.98 | True | 9 | 7 | 7 | -8.35 | True | -0.49 |
| PF33 | 3.9 | True | 9 | 7 | 7 | 4.19 | True | 0.64 |
| PF18 | -5.02 | True | 9 | 7 | 5 | -2.79 | True | 0.08 |

**Findings.**
- **PF30** (LLC-enriched; −8.4 pp at t0) and **PF33** (Calu-3-enriched; +4.2 pp) keep sign *and* complete separation in every informative check (7 of the 9; the other two are <1 s strata with zero phenotype trajectories); the differences are largest at ≥ 2 s.
- **PF10** (Calu-3-enriched; +10.4 pp) keeps sign in 9/9 and separation in 5/9 — separated for all durations, ≥ 2 s and standardised, but not in the <1 s and 1–2 s strata, where the contrast is smaller (+4 to +8 pp) and the wells overlap. The cross-cell-line PF10 difference is therefore carried mainly by longer-observed trajectories.
- **PF18** (LLC-enriched) is the weakest: sign 7/9, and the unconditional contrast is ≈ 0 (+0.08 pp at t0).
- **Not an isolated cell-line effect:** Calu-3 is D2 and LLC is D1, with different wells, preparations and sessions. The data cannot attribute these differences to the cell line.

**Within LLC-MK2 (D1, S20, t0): Wuhan, active, inactive** (conditional prevalence):

| Family | Contrast (a − b) | a % | b % | Diff (pp) |
|---|---|---|---|---|
| PF10 | Wuhan − NL63 active | 16.71 | 21.95 | -5.24 (3/2) |
| PF10 | Wuhan − NL63 inactive | 16.71 | 30.71 | -14.00 ✓ (3/2) |
| PF10 | NL63 active − NL63 inactive | 21.95 | 30.71 | -8.76 ✓ (2/2) |
| PF11 | Wuhan − NL63 active | 5.00 | 12.30 | -7.30 ✓ (3/2) |
| PF11 | Wuhan − NL63 inactive | 5.00 | 16.92 | -11.92 ✓ (3/2) |
| PF11 | NL63 active − NL63 inactive | 12.30 | 16.92 | -4.62 ✓ (2/2) |
| PF18 | Wuhan − NL63 active | 9.87 | 8.18 | +1.69 (3/2) |
| PF18 | Wuhan − NL63 inactive | 9.87 | 11.26 | -1.39 (3/2) |
| PF18 | NL63 active − NL63 inactive | 8.18 | 11.26 | -3.08 ✓ (2/2) |
| PF30 | Wuhan − NL63 active | 12.42 | 11.04 | +1.38 (3/2) |
| PF30 | Wuhan − NL63 inactive | 12.42 | 12.38 | +0.05 (3/2) |
| PF30 | NL63 active − NL63 inactive | 11.04 | 12.38 | -1.33 (2/2) |
| PF33 | Wuhan − NL63 active | 5.30 | 1.61 | +3.69 (3/2) |
| PF33 | Wuhan − NL63 inactive | 5.30 | 1.74 | +3.55 ✓ (3/2) |
| PF33 | NL63 active − NL63 inactive | 1.61 | 1.74 | -0.14 (2/2) |

Within LLC, Wuhan < active < inactive again holds for PF11 (and PF10), PF33 is Wuhan-enriched (+3.7/+3.6 pp vs active/inactive), and PF30 is *not* condition-specific on LLC (Wuhan − inactive +0.05 pp) — on LLC it is common in every condition, which is more consistent with an association with the cell environment (or with that session) than with a virus-specific phenotype; on Calu-3 it is Wuhan-enriched (§3.2).

### 6.3 Variants (Wuhan vs Omicron)

Omicron exists only on Calu-3 D1 S24 (with Wuhan and both NL63 conditions) and on Calu-3 D2 S20 (with NL63-active only). Variant-enriched phenotypes (PF13 +4.7 pp vs inactive, PF18 +4.1 pp, PF28 +3.7 pp vs active) are small and **cannot be tested on a second population with the right comparator**; PF25's Omicron − Wuhan excess falls from +2.86 to +1.32 pp at t0. Multi-state behaviour is indistinguishable between the variants (§4). The data therefore do not support a variant-specific surface-motion signature beyond small, unreplicated composition differences.

---

## 7. Literature-informed hypotheses

**Status of the literature check.** Conca et al. 2025, Abidine et al. 2022 and Naskalska et al. 2019 were verified against their abstracts/metadata via web search (full texts not opened). Milewska et al. 2018, Christie et al. 2022 and Castillo et al. 2022 are taken from the project brief; the corresponding searches were refused by the search backend, so **they are not independently verified in this report**. A search cannot establish novelty: statements that something has "not been reported" are unverified.

| Source | What it reports (as verified or briefed) | Relevance and limit |
|---|---|---|
| Conca et al., *Anal. Chem.* 97(8):4318–4328 (2025), DOI 10.1021/acs.analchem.4c04283 ([record](https://research.chalmers.se/publication/545311)) — verified | Spike-decorated **liposomes (virion mimics)** on supported membranes from Calu-3 cells; Omicron BA.1 shows higher affinity (higher association rate) with heparan sulfate reported as a main driver (~10×) | Same lab, different readout (binding kinetics on isolated membranes, not trajectories on live cells); does not predict motion directly |
| Abidine et al., *Viruses* 14(8):1836 (2022), PMID 36016458 ([PMC9412521](https://pmc.ncbi.nlm.nih.gov/articles/PMC9412521/)) — verified | HSV-1 single-virion tracking: confined vs free diffusion regulated by cell-surface GAGs; **heparan sulfate restricts mobility**, chondroitin sulfate and gC mucin-like domain promote diffusion | Conceptual precedent for GAG-dependent confinement/free diffusion; HSV-1 ≠ coronaviruses |
| Naskalska et al., *J. Virol.* 93(19) (2019), DOI 10.1128/JVI.00355-19 ([PMC6744225](https://pmc.ncbi.nlm.nih.gov/articles/PMC6744225)) — verified | NL63 **M protein** mediates attachment to heparan sulfate proteoglycans; spike-free VLPs bind cells | Supports HS-mediated NL63 attachment; says nothing about inactivated particles |
| Milewska et al. 2018, PMID 29142129 — **from brief, not verified here** | Briefed as ACE2-associated, actin-dependent NL63 entry in LLC-MK2 | If correct, motivates cytoskeleton/receptor hypotheses |
| Christie et al. 2022, PMID 36490345 — **from brief, not verified here** | (not characterised) | Not used for any claim |
| Castillo et al. 2022, PMID 35863002 — **from brief, not verified here** | Briefed as NL63 susceptibility/ACE2 across cell models | If correct, cell-line ACE2 differences are a plausible alternative |

Each hypothesis is stated as: **what the data show → what the literature establishes → hypothesis → alternatives → discriminating experiment.** *Nothing here claims a molecular mechanism, receptor binding, entry, infectivity or internalisation from trajectory motion.*

**H1 — Glycocalyx / heparan sulfate restricts particle mobility differently on different cells.**
*Data:* NL63-active phenotype composition differs between Calu-3 and LLC-MK2 at matched t0 and duration (§6.2); PF30 is common on LLC regardless of virus. *Literature:* HS restricts HSV-1 mobility and CS promotes diffusion (Abidine 2022); HS mediates NL63 attachment (Naskalska 2019). *Hypothesis:* cell-specific GAG composition shifts the balance between confined/immobile and free trajectories. *Alternatives:* session or preparation effects (cell line ≡ session here); different ACE2 levels (Castillo 2022, unverified); particle preparation. *Test:* heparinase / chondroitinase or sodium chlorate treatment, HS-deficient vs wild-type cells, on both cell lines in the same session.

**H2 — SARS-CoV-2 and NL63 differ in how dynamically they interact with the surface.**
*Data:* Wuhan has a larger duration-independent multi-state excess on D2 and LLC (§4); Omicron ≈ Wuhan; the excess grows with observation duration. *Literature:* Omicron's higher HS affinity (Conca 2025, liposomes) did **not** translate into a distinct motion signature here. *Hypothesis:* SARS-CoV-2 particles undergo more reversible transitions between surface states (more dynamic binding/unbinding) than NL63, which is more "all-or-none". *Alternatives:* density-dependent tracking behaviour altering the reconstructed trajectories (Task 4; not distinguishable from longer biological observability with these data, and both may contribute); different particle size, labelling or aggregation; observation-window selection. *Test:* matched-density, matched-labelling comparisons; kinetic (on/off) measurements; fixed-window analyses at several frame intervals.

**H3 — Inactivation changes particle–surface interaction.**
*Data:* immobile-type phenotypes are ordered Wuhan < NL63-active < NL63-inactive in three populations (§1, §3). *Literature:* none verified specifically for inactivated NL63. *Hypothesis:* inactivated particles are more often immobile on the surface. **The inactivation method is not available to this analysis and must be supplied before any interpretation.** *Alternatives:* altered surface proteins, aggregation or altered detectability, differences in observation duration/tracking, preparation-day effects. *Test:* alternative inactivation methods, aggregation/size measurements (e.g., intensity distributions per particle), dose-matched controls.

**H4 — Receptor organisation, membrane domains and cytoskeleton shape trajectory sub-types.**
*Data:* small active-enriched PF09 (directed→confined) on D1; cell-line-specific PF10/PF33 composition. *Literature (unverified here):* ACE2-associated, actin-dependent NL63 entry (Milewska 2018, per brief). *Hypothesis:* a sub-population of trajectories reflects receptor-associated or cytoskeleton-coupled motion. *Alternatives:* PF09 rests on n = 1 on D2 and 20 trajectories on D1 — too weak to interpret. *Test:* ACE2 blocking or knock-down; latrunculin/cytochalasin; co-localisation with membrane markers.

**Candidate "discoveries" — exploratory, not established.** (i) At matched observation time SARS-CoV-2 trajectories show more state changes than NL63 on Calu-3 D2 and LLC-MK2, but not clearly on D1. (ii) The ordering Wuhan < NL63-active < NL63-inactive in immobile-type phenotypes recurs on three populations. (iii) NL63-active composition differs between cell lines in a duration-independent way (PF30 ↑ LLC; PF10/PF33 ↑ Calu-3). (iv) Pooled multi-state prevalence is confounded by observation duration, and detected-particle density co-varies with observation duration in these movies — a methodological finding that affects how future single-virus-tracking comparisons should be controlled. Whether any of these has been reported for these viruses could not be established.

---

## 8. Limitations

- **Replication is thin.** Most conditions have 2 wells (some 1 or 3); D1 Wuhan at t0 is a single well; D2 NL63-active is a single well on S24. "Complete separation" with 2 vs 2 wells can occur by chance in ~1/3 of random orderings; differences ÷ well SD rest on 1–4 degrees of freedom.
- **Confounding.** Cell line ≡ session ≡ acquisition setting (LLC is all D1/S20; Omicron D2 is S20-only; D1 Wuhan t0 is S33 for one well). Day, preparation and density cannot be separated.
- **Frozen FULL models are not held-out.** FULL-model comparisons used labels learned on these populations. S24-fitted families cannot be evaluated on LLC/S20 (**Task 6 — frozen S24-model projection onto S20 trajectories — was omitted**: the PCA/GMM objects are pickles of project-specific classes and the GMM pickles are 271 bytes, so reconstruction would need non-trivial debugging; and S20 differs from S24 in frame interval while the F2 state descriptors in PF07/PF09 were never frame-interval tested, so projections would be unvalidated by construction).
- **Reliability.** DC-MSS state-based descriptors were never perturbation-tested; the state-definition check used an *inferred* per-movie threshold and did not rerun DC-MSS. Frozen-label filters test selection robustness, not clustering stability. Segment D is per-frame and compresses gaps.
- **Observation duration is a selection variable.** Conditioning on duration can select different particle sub-populations; filters change condition-dependent fractions of the data (14–93 % retained).
- **Density.** Detected-particle density is a post-hoc covariate, not virus concentration, and density-dependent tracking behaviour (technical) and longer biological observability (which also raises detected density) are both plausible and cannot be separated here; the tracks-per-1000-detections ratio is the reciprocal of mean track length and is not independent evidence for either; LLC has no density summary.
- **Catalogue.** PF21's representative is unresolved; whether earlier Branch-B modules shared the noise-string bug was not re-checked; PF25's recurrence with the earlier F1 GMM k = 4 candidate is not established; catalogue "recurrence across models" is not independent validation.
- **Literature.** Three of six references are unverified here; novelty is unverified.
- **Sample.** The unknown NL63 inactivation method limits H3.

---

## 9. Presentation summary (for slides)

1. **Question.** How do single SARS-CoV-2 / NL63 particles move on Calu-3 and LLC-MK2 surfaces, and are differences real or artefacts of acquisition?
2. **Approach.** 77,184 tracked particles, 23 wells; DC-MSS states; unsupervised phenotypes catalogued (not a classifier); **well = replicate**; every claim re-checked against replicate wells, duration and selection.
3. **Replicated:** immobile-type phenotypes (PF11, PF10) ordered Wuhan < NL63-active < NL63-inactive on 3 populations; PF07 long immobile particles enriched in Wuhan on both Calu-3 days.
4. **Duration matters:** SARS-CoV-2's extra state switching is mostly duration on Calu-3 D1, but ~half survives on Calu-3 D2 and LLC-MK2 at matched observation time.
5. **Day effect:** Wuhan shifts ~6× more between days than NL63-inactive, tracking detected density and observation duration — still unresolved, not a concentration claim.
6. **Cell lines:** NL63-active composition differs (PF30 ↑ LLC; PF10/PF33 ↑ Calu-3) at t0 and across duration strata — confounded with session.
7. **Honest limits:** 2 wells per condition, FULL models not held-out, DC-MSS states untested for frame interval, inactivation method unknown.
8. **Three hypotheses to test** (below): attachment-factor usage; inactivation; cell-surface organisation.

### Three hypotheses for the presentation

These condense §7: P-H1 ≈ H2 (with H1), P-H2 ≈ H3, P-H3 ≈ H1 + H4. Each is a hypothesis about particle–surface interaction, **not** a claim about receptor binding, entry, infectivity or internalisation, and none can be tested with trajectories alone.

**P-H1 — Different attachment-factor usage gives different motion fingerprints (SARS-CoV-2 vs NL63).**
- *Our evidence:* (a) immobile-type phenotypes (PF11, PF10) are more prevalent in NL63 than in Wuhan — replicated on three populations, but FULL-model labels (not held-out); (b) SARS-CoV-2 trajectories show more state switching, **but on Calu-3 D1 this is mostly observation duration**; about half persists on Calu-3 D2 and LLC-MK2 after duration standardisation (§4). Omicron ≈ Wuhan.
- *Literature:* NL63 M protein mediates attachment to heparan sulfate proteoglycans (Naskalska 2019, verified); heparan sulfate is reported as a main driver of variant-dependent spike binding to Calu-3-derived membranes, tested with spike-decorated liposomes rather than virions (Conca 2025, verified). That both viruses use ACE2 and that SARS-CoV-2 spike interacts with HS are standard background but **were not verified in this session** — cite primary sources on the slide.
- *Hypothesis:* the two viruses differ in how they engage attachment factors (HS vs receptor), changing the probability of restricted motion and of switching between surface states. "Multivalent" is **not** supported by any measurement here and should not be stated.
- *Counter-consideration:* Omicron's reported higher HS affinity did not produce a distinct motion signature, so HS affinity alone does not predict these phenotypes.
- *Alternatives:* virus preparation, labelling or particle-size differences; observation-duration selection; density-dependent tracking behaviour vs longer biological observability (not separable here).
- *Strength:* moderate for "the viruses differ"; low for the attachment-factor explanation.

**P-H2 — Inactivation shifts the balance of surface-motion behaviours (NL63 active vs inactive).**
- *Our evidence — the clean comparison is active → inactive:* PF11 +6.28 / +5.87 / +4.62 pp (Calu-3 D1, D2, LLC), separated in each; the D2 active comparator is a single well and the D1 difference is small relative to well spread (÷SD 1.44). PF10 (conditional) is higher in inactive in all three, but separated only on LLC (D1 not separated; D2 single active well). The Wuhan → active step is a *virus* difference, not an inactivation effect (D2: +0.89 pp, single active well).
- *Caveats:* the unconditional PF10 contrast reverses on D2 and LLC; mean immobile occupancy does not follow the ordering on D2 (inactive − Wuhan −4.50 pp, not separated).
- *Hypothesis:* the inactivation treatment alters particle–surface interaction — through altered surface properties or particle aggregation — so inactivated particles are more often immobile. Altered detectability or observation duration are further alternatives.
- *Missing information:* **the inactivation method.** No more specific explanation should be proposed before it is known.
- *Strength:* moderate for "active and inactive particles behave differently"; no support yet for any specific mechanism.

**P-H3 — Cell-surface organisation influences temporal motion phenotypes (Calu-3 vs LLC-MK2).**
- *Our evidence (NL63-active only):* conditional phenotype composition differs between Calu-3 (D2, S20) and LLC-MK2 (D1, S20) at t0, and after duration standardisation: PF10 +10.4 pp, PF33 +4.1, PF30 −8.2, PF18 −2.9 pp (Calu-3 − LLC); PF30 and PF33 keep sign and complete separation in every informative check (§6.2). Wuhan was not compared across cell lines with the same controls, so "the same viral condition" is established for NL63-active only.
- *Hypothesis:* differences in glycocalyx composition (HS/CS), receptor distribution and cortical actin organisation contribute. **None of these was measured**; species and tissue of origin (human lung vs monkey kidney), ACE2 level and preparation are equally plausible candidates.
- *Limitation:* cell line cannot be separated from experimental session (Calu-3 D2 vs LLC D1) in this dataset.
- *Strength:* moderate for "the NL63-active phenotype mix differs"; low for any cell-surface explanation.

**Discriminating experiments (one line each).** P-H1: heparan sulfate lyase / sodium chlorate on both viruses in one session. P-H2: alternative inactivation methods plus per-particle intensity/size distributions to test aggregation. P-H3: both cell lines in the same session, with HS/CS removal, ACE2 blocking and actin perturbation.

---

## Appendix — outputs

`final_targeted_validation_v1/` — `reports/final_scientific_findings.md` (this file); `figures/fig1_temporal_complexity_duration_control.png`, `fig2_descriptor_phenotype_sensitivity.png`, `fig3_detected_density.png`, `fig4_nl63_active_cross_cell_line.png`; `tables/t0_*` (noise flags, corrected catalogue, denominator audit), `t1_*` (prevalence, 688 pairwise contrasts, evidence table, day stability), `t2_*` (duration-controlled temporal complexity), `t3_*` (filters, state definitions, threshold inference, prior reliability), `t4_*` (density), `t5_*` (cross-cell-line); `logs/`. Scripts: `fingerprint/run/v1_evidence.py`, `v2_temporal.py`, `v2b_figure.py`, `v3_sensitivity.py`, `v4_density.py`, `v5_crosscell.py`, `v6_assemble_report.py`.
