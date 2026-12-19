# Final exploratory analysis — temporal and spatial signatures of virus–cell interactions

Reused tables only (segments, trajectory metadata, phenotype labels, density table). No model refit, PCA, DC-MSS rerun, catalogue rebuild or new feature extraction. Equal-well weighting throughout; the well is the replicate unit; no trajectory-level hypothesis tests. All statements describe **observed** state sequences, not binding/unbinding events. "Free" and "directed" are *mobile*; "immobile" and "confined" are *restricted*. FULL-model labels (PF07/PF11) are not held-out; recurrence across models is not independent validation. Novelty cannot be established from these data.

Scripts: `fingerprint/final/runs.py`, `fingerprint/run/w1_motifs.py`, `w1b_figure.py`, `w2_episodes.py`, `w2b_figure.py`, `w3_spatial.py`. Tables: `tables/w1_*`, `w2_*`, `w3_*`. Figures: `figures/fig1_transition_fingerprints.png`, `fig2_immobile_episodes.png`, `fig3_spatial_pilot.png`.

## 0. Integrity checks that shape the interpretation

* Segments tile every track exactly: of 86,665 segment boundaries, **0** cross unobserved frames and 0 are non-contiguous. Missing frames lie *inside* 45.1 % of segments, so no transition spans a gap; the duration of a segment is `(end − start frame) × frame interval` (gap-spanning). Merged runs therefore use the same convention.
* `class_final` differs from original `class_dcmss` only by confined→immobile reclassification (21 % of segments). Every motif result below was recomputed under both; where it changes, it is stated.
* Duration is the main confounder (Wuhan trajectories are longer). Comparisons are duration-standardised over the five strata used earlier (strata supported in every well of the pair), and repeated in the first 1 s and 2 s of tracks lasting ≥ 1 s / ≥ 2 s.
* Tracks per 1,000 detections is the reciprocal of mean track length; it is not independent evidence for or against mislinking.

## 1. Three strongest additional findings

### Finding 1 — Restricted starts are released to mobile states far more often for Wuhan than for NL63 (particle-associated; recurs in three environments)

Among trajectories that **start** restricted, the share that later contain a free/directed run (equal-well %, raw; individual wells in brackets):

| | Wuhan | NL63 inactive | NL63 active | Omicron |
|---|---|---|---|---|
| Calu-3 D1 S24 | 29.2 (36.2; 22.2) | 10.7 (11.2; 10.2) | 11.7 (8.7; 14.8) | 23.6 (26.1; 21.1) |
| Calu-3 D2 S24 | 25.0 (25.6; 24.4) | 6.6 (6.5; 6.6) | 7.6 (single well, 79 trajectories) | – |
| LLC-MK2 S20 t0 | 18.2 (14.0; 23.1; 17.5) | 3.3 (3.5; 3.1) | 4.4 (4.0; 4.9) | – |

Duration-standardised Wuhan − inactive: **+22.6 / +13.1 / +13.2 pp**, complete well separation in all three populations (≥ 93 positive trajectories on the smallest side); same sign in the first 1 s, first 2 s and under original DC-MSS. Wuhan − active: +13.4 / +11.6 / +11.7 pp, same sign everywhere but only one active D2 well (6 positives), so it fails the pre-set robustness rule and is **supportive, not confirmed**. Active − inactive is small (+6.2 / +1.3 / +0.9), so the contrast is Wuhan vs NL63, not active vs inactive.
Companion contrasts (Wuhan − inactive, standardised; all same sign in D1/D2/LLC and in dcmss): immobile→free among initially immobile trajectories +17.5 / +6.3 / +8.2; confined→immobile among initially confined −9.0 / −5.7 / −5.6; mobile→restricted onset +2.2 / +3.8 / +5.7 (all trajectories); free→confined among multi-state +9.4 / +4.5 / +5.7.
Step-level view (Fig. 1B): after a confined run, Wuhan returns to free 76 / 62 / 55 % vs inactive 48 / 51 / 35 % (+28 / +11 / +20 pp, all separated). **Sensitivity:** this step-level contrast is *not* preserved under original DC-MSS (−1 / −8 / +6 pp), because it depends on where confined ends and immobile begins; the trajectory-level release result above *is* preserved.

*Duration/technical:* Wuhan tracks are longer, which gives more opportunity for release; standardisation and the 1 s/2 s windows keep the sign. The share of trajectories **starting** restricted (−11.3 / −8.3 / −33.6 pp) is duration-dependent (it fails the first-1 s sign check; raw D2 is reversed: Wuhan 45.8 vs 39.8 %) and is *not* claimed.
*Negative/mixed:* increasing vs decreasing mobility trend and "restored vs persisting after onset" (+2.9 / −4.1 / +3.6 pp Wuhan − inactive) change sign between populations and are not findings.

*Hypothesis, literature-informed:* the SARS-CoV-2 spike and NL63 (whose M protein binds heparan-sulfate proteoglycans; Naskalska 2019, J Virol 93(19)) use different attachment machinery, and surface glycan composition can tune mobility (HS restricting vs CS promoting diffusion for HSV-1; Abidine 2022, Viruses 14:1836; HS as the main driver of Omicron BA.1's higher affinity in a spike-liposome/Calu-3 supported-membrane model; Conca 2025, Anal Chem 97:4318 — a reduced system, not virions on live cells). Compatible reading: Wuhan restricted states are more transient or more heterogeneous in their engagement. Omicron in the same D1 session (23.6 %) groups with Wuhan, which suggests a virus-class grouping within one day (the wells still differ).
*Alternatives:* inactivation method is unknown (inactive NL63 may be aggregated/altered particles, which would also make immobile tracks persist); particle brightness/size or tracking differences between viruses; day/session; wells differ in cell condition. **No mechanism, entry, infectivity or receptor-binding claim is made.**

### Finding 2 — Immobility has a short-observed and a movie-limited long-observed regime; long Wuhan immobile tracks are right-censored, not completed events

* **Whole-track immobility, observed duration** (equal-well median / p75 / p90 of entirely-immobile tracks, s): Wuhan 16.3 / 56.3 / 59.9 (D1), 10.4 / 43.8 / 59.9 (D2), 13.2 / 46.1 / 59.7 (LLC); NL63 inactive 1.9 / 4.6 / 21.5, 1.4 / 3.1 / 12.5, 1.4 / 4.1 / 16.0; NL63 active (LLC) 1.5 / 4.6 / 20.7. Movie length is 59.9 s. Every Wuhan well median exceeds every inactive well median (3.1–29.3 vs 1.1–2.1 s).
* **No crossover in duration strata:** within each total-duration stratum ≥ 1 s Wuhan tracks are *less* often entirely immobile than NL63 inactive (≥ 5 s: 35 vs 55 % D1, 40 vs 62 % D2, 64 vs 87 % LLC; −8.4 / −13.6 / −28.2 pp overall after standardisation, complete separation, same sign under dcmss). Wuhan's prolonged immobility is therefore a **subset**, not a general tendency toward whole-track immobility. Raw D2 (16.2 vs 17.3 %) hides this because Wuhan tracks are longer.
* **The prolonged subset reaches the end of the movie** (Calu-3 D1 / D2): PF07-labelled Wuhan tracks end while immobile in 98.7 / 92.3 %, reach the movie end in 65.8 / 51.3 %, start at the movie start in 64.4 / 60.5 %, with median 59.9 / 43.3 s and median observed fraction of available time 1.00 / 0.96. Other Wuhan tracks ≥ 10 s (non-PF07): 45 / 30 % reach the movie end; NL63-inactive tracks ≥ 10 s: 33 / 25 %. Observation duration here is bounded by the acquisition, so **a trajectory ending while immobile is not evidence of a completed attachment event, and the lifetime of these states is unknown** (movie end is approximated from the latest segment end of each movie).
* **Exit hazard falls with dwell time** (censoring-aware; episodes with observed onset; per s): Wuhan D1 0.43 → 0.014, D2 0.30 → 0.015, LLC 0.17 → 0.022 from the 0.5–1 s to the ≥ 10 s band; NL63 inactive 0.275 → 0.029, 0.14 → 0.058, 0.17 → 0.025. A non-constant hazard indicates a mixture of faster- and slower-leaving observed episodes (or censoring structure); the ≥ 10 s band rests on few events. Most NL63 immobility has no observed onset (only 175 of D2 episodes have one vs 1,058 for Wuhan), which is why exit estimates there are thin.
* **Later states:** among immobile-containing tracks, Wuhan more often has an immobile episode followed by a mobile state (+10.7 / +5.5 / +5.0 pp, dcmss standardised; final +12.1 / +4.9 / +8.5). Repeated immobile episodes are higher for Wuhan under original DC-MSS (+9.0 / +12.7 / +10.8) but **not robust** under final states (−1.0 / +1.9 / +6.5): treat as sensitive to the immobile definition.
* **Density:** movie-level within-well Spearman for Wuhan S24 t0 (25 movies, 3 wells): density vs PF07 prevalence +0.57 (wells +0.30 / +0.50 / +0.92), vs median duration +0.56, vs followed-by-mobile +0.79, vs whole-track immobility +0.20. Prolonged immobility therefore **remains density-associated**, but so do other conditions (PF07 prevalence: Omicron +0.56, inactive +0.36, active +0.33), so density-dependent detection/linking and biology cannot be separated here. Wuhan D2 is ~1.8–2× denser than D1; the D1-W2 vs D2 density-matched subset was not run.

*Hypothesis:* the difference is compatible with NL63-inactive restricted motion being predominantly brief and Wuhan additionally having a minority of tracks that stay put for the whole observable time (PF07-like). *Alternatives:* non-cell-associated particles (coverslip/debris) cannot be excluded without a cell mask; density-dependent linking; photobleaching/drift; a mixture of populations rather than a single "bound" state.

### Finding 3 — Within the same well, immobile occupancy is higher in later movies, across viruses and both cell lines (environment/time-associated; exploratory)

Duration-standardised immobile occupancy (% of observed time), t0 → 30 min, same well (11 wells, 4 viruses, both cell lines; different movies at each time): Calu-3 D1 inactive 10.5 → 37.1, Omicron 6.6 → 14.1, active 10.8 → 2.0 (**the one exception**); Calu-3 D2 Wuhan 20.3 → 30.0, inactive 17.0 → 36.5, active (S20) 36.2 → 50.1, Omicron (S20) 36.6 → 60.4; LLC Wuhan 44.1 → 67.2 and 30.1 → 46.0, active 54.3 → 81.4, inactive 50.5 → 77.3. **10 of 11 wells rise, median +19.5 pp (range +7.5 to +27.1 among the ten); the same 10/11 under original DC-MSS.** The single 60-min well (LLC Wuhan W1) is non-monotonic (44.1 → 67.2 → 49.8). Multi-state fraction (standardised) rises for Wuhan in 3/3 wells (+1.2, +1.2, +3.4 pp) and falls for NL63 active in 3/3, but magnitudes are small and inactive/Omicron are mixed — descriptive only. (`w1_time_course_*.csv`)

*Alternatives:* movies are different fields of view and order of imaging, so time since inoculation is confounded with focus drift, bleaching, local cell coverage and sampling; movie-level density by window was not checked; n = 11 wells, one well per condition per setting. This is a hypothesis for a designed time-course, not an established kinetic.

## 2. Observation that is shared by viruses but technically fragile (not counted among the three)

Calu-3 vs LLC-MK2 differ in sequence structure for all three viruses: after a free run, the next run is confined in Calu-3 but immobile in LLC (free→confined +43 Wuhan / +41 inactive / +36 active pp; free→immobile −37 / −45 / −34; immobile→free −39 / −41 / −27; 2–3 wells per side for the cited steps, complete separation). It **disappears under original DC-MSS** (free→confined +9, free→immobile −7, immobile→confined −4 pp for active) and is smaller in the first 1 s. The locus is the confined/immobile boundary, which depends on session (20 vs 24 ms, localisation precision), and cell line ≡ session ≡ setting is fully confounded. It shows the sequence grammar of restriction is session-sensitive; it is not a biological statement about cells.

## 3. All nine predefined motifs (final states, % of all trajectories, equal-well; Wuhan / active / inactive; trajectories with the motif)

| motif | Calu-3 D1 | Calu-3 D2 | LLC S20 | W−inact D1 / D2 / LLC (pp, std) | W−act D1 / LLC | Calu−LLC active |
|---|---|---|---|---|---|---|
| Free→confined | 5.86 / 2.50 / 2.77 (142/110/105) | 8.20 / 2.29 / 2.32 (667/6/114) | 3.80 / 1.01 / 0.69 (443/43/30) | +2.0* / +3.2* / +2.5* | +0.6 / +2.2* | +2.0* |
| Confined→immobile | 1.65 / 1.18 / 2.74 | 6.63 / 1.53 / 1.93 | 3.24 / 1.18 / 1.20 | −1.9* / +1.1 / +0.8 | −0.7* / +1.0 | +2.0* |
| Immobile→confined | 1.54 / 1.15 / 2.55 | 7.11 / 1.91 / 1.91 | 2.88 / 1.26 / 1.16 | −1.3 / +1.5 / +0.7 | 0.0 / +0.6 | +1.1* |
| Immobile→free | 2.29 / 0.54 / 1.23 | 3.98 / 0.38 / 0.75 | 5.65 / 1.75 / 1.72 | +0.3 / +0.9 / +2.3* | +0.4* / +2.1* | −0.2 |
| Free→confined→free | 1.65 / 0.52 / 0.40 | 2.85 / 0.38 / 0.41 | 0.79 / 0.21 / 0.05 | +0.8* / +1.3* / +0.6* | +0.1 / +0.4 | +0.6* |
| Free→immobile→free | 0.44 / 0.15 / 0.29 | 1.00 / 0.00 / 0.16 | 2.66 / 0.60 / 0.62 | 0.0 / 0.0 / +1.4* | 0.0 / +1.3* | −0.1 |
| Immobile→mobile→immobile | 0.78 / 0.15 / 0.61 | 1.77 / 0.00 / 0.42 | 3.95 / 0.98 / 1.07 | −0.1 / −0.5 / +1.8* | +0.1 / +1.9* | −0.3* |
| Free→confined→immobile | 0.16 / 0.04 / 0.11 (6/2/4) | 0.83 / 0.00 / 0.02 (64/0/1) | 0.13 / 0.00 / 0.02 (15/0/1) | 0.0 / +0.7* / +0.1 | 0.0 / +0.1* | +0.2* |
| Confined→directed→confined | 0.00 / 0.02 / 0.02 (0/1/1) | 0.05 / 0.00 / 0.00 (3/0/0) | 0.00 / 0.03 / 0.00 (0/1/0) | ≈ 0 | ≈ 0 | ≈ 0 |

\* complete well separation, ≥ 2 wells per side. Positive-trajectory counts for every motif and population are in `w1_all_nine_motifs_summary.csv` and `w1_motif_prevalence_by_condition.csv`. Negative/neutral results: **confined→directed→confined is essentially unobservable** (≤ 3 trajectories per population); free→confined→immobile is rare (a direct confined stage before immobility is uncommon in LLC); free→immobile→free and immobile→mobile→immobile differ mainly in LLC (Wuhan 2.7 % / 4.0 % vs ~0.6 % / ~1.0 % NL63); the all-trajectory motif contrasts are small in absolute terms because motifs need ≥ 2 runs (most tracks are single-state). Among the contrasts that were evaluated, 8 of 171 met the full robustness rule, all Wuhan − NL63 inactive (`w1_consistent_contrasts.csv`, `w1_strongest_cross_population_contrasts.csv`).

## 4. Spatial pilot (Task 3; not a finding)

Per-trajectory mean coordinates only (no spot scan); one point per trajectory; 12 movies chosen by rule (the median-trajectory-count movie of each Calu-3 D2 S24 and LLC S20 t0 well); 20-unit bins (units as stored; presumed µm, not confirmed); bins need ≥ 8 trajectories; permutation reference shuffles the immobile-dominated label (time-fraction immobile ≥ 0.5) within duration strata while keeping locations.
* Prevalence varies across bins beyond the duration-preserving shuffle in 9 of 12 movies (p ≤ 0.004), but **split-half (early vs late start frames) reproducibility is significant in only 2 of 8 evaluable movies** (LLC W1 r = 0.44, W8 r = 0.95; 4 movies have too few bins). Prevalence also tracks local median duration (ρ up to +0.88), edge distance (up to ±0.72) and local sampling, and coverage is very uneven (e.g. Calu3 D2 W1 occupied a band of the field).
* A repeated detection of one immobile particle that fragments into several short tracks would inflate recurrence; fragmentation could not be excluded. No hotspot is identified as a receptor cluster, membrane domain or attachment site. Larger, pre-planned sampling would be needed.

## 5. Mapping onto the three requested components

1. **Particle-associated, recurring across cellular environments:** Finding 1 (release from restricted starts; Wuhan vs NL63) and the Wuhan-specific long-observed immobile subset of Finding 2 (present in Calu-3 D1, D2 and LLC).
2. **Environment/session-associated, shared by viruses:** the t0 → 30 min rise of immobile occupancy (Finding 3), the higher baseline immobility in LLC (raw equal-well share of trajectories with any immobile run, NL63 inactive: 22.9 % Calu-3 D1, 21.6 % Calu-3 D2 vs 55.0 % LLC; whole-track immobility Wuhan 7.7 / 16.2 vs 26.9 %, inactive 17.3 / 17.3 vs 50.7 %; session-confounded), and the confined/immobile-boundary-dependent Calu-3 vs LLC sequence shift (Section 2).
3. **Temporal evolution and reversibility of restricted motion:** release rates and later-state composition (Finding 1/2), the falling exit hazard (Finding 2) and the within-well time-course (Finding 3). Reversibility is a property of observed sequences; the movie bounds what can be seen.

## 6. Not done / limits

No D1-W2 vs D2 density-matched subset; no movie-level density comparison by time window; cell mask or particle-size information unavailable; movie end approximated from segments; coordinate units unconfirmed; PF07/PF11 labels are FULL-model, not held-out; Milewska 2018, Castillo 2022 and Christie 2022 remain unverified and are not relied on; the inactivation method for NL63 is unknown. Findings 1 and 2 are the strongest for a presentation; Finding 3 is a design suggestion (same-well time-course with fixed fields of view); Section 2 and Section 4 are cautionary results.
