# Automatic motion phenotype catalogue

Generated from 192 clustering models (2 model families) without refitting anything.

Primary evaluation population: **Calu-3, day 1, 23.9 ms (primary)**.

> Primary evaluation population: one cell line, one session, one acquisition setting, all four viral conditions. Caveat: the two Wuhan wells differ in acquisition window (W1 = 30 min, W2 = t0) whereas the other three conditions contribute both windows.


## How to read this catalogue


Each row of the catalogue is a *phenotype family*: a motion phenotype that
several independent clustering models rediscovered. The representative cluster
of a family is the one whose membership is most central to the family and
which scores well on mathematical quality, biological consistency, technical
quality and observational support.

Recurrence across models is **not** independent biological validation. The
models share descriptors, preprocessing and trajectories, so rediscovery is
expected and says more about the stability of the partition than about
biology.

Prevalence is **equal-well weighted** throughout: the mean over wells of the
within-well prevalence. Trajectories from one well are not independent
biological replicates and are never counted as such.


## 1. The catalogue

**34 phenotype families** (12 global, 22 multi-state), from 320 shortlisted clusters.


![master heatmap global](../figures/master_heatmap_global.png)


### Multi-state families

Conditional prevalence is the share of the *multi-state* trajectories; unconditional prevalence is the share of all trajectories of the population. Both are reported because a phenotype can be a large share of a small subpopulation.


![master heatmap multistate conditional](../figures/master_heatmap_multistate_conditional.png)


![master heatmap multistate unconditional](../figures/master_heatmap_multistate_unconditional.png)


### Catalogue table

| phenotype_family_id | analysis | descriptive_motion_label | phenotype_category | top_condition | preferred_conditions | prevalence_NL63_active | prevalence_NL63_inactive | prevalence_Omicron | prevalence_Wuhan | prevalence_range_pp | biological_specificity_entropy | range_over_within_well_sd | well_consistency | n_trajectories | n_movies_present_total | n_wells_present_total | technical_quality_flag | family_size | family_n_models |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PF01 | global | persistently free, short-lived, high mobility, near-Brownian | universal | Wuhan | NL63_active+Omicron+Wuhan | 0.7303 | 0.6309 | 0.7108 | 0.7503 | 11.9473 | 0.0015 | 2.4898 | 0.8333 | 11939.0 | 78.0 | 8.0 | False | 69 | 49 |
| PF02 | multi_state | predominantly free, medium-duration, high mobility, near-Brownian, single transition | universal | Wuhan | NL63_active+Omicron+Wuhan | 0.7566 | 0.5847 | 0.7636 | 0.8155 | 23.0816 | 0.0053 | 5.5351 | 1.0 | 1801.0 | 77.0 | 8.0 | False | 57 | 43 |
| PF03 | multi_state | predominantly immobile, long-lived, low mobility, strongly subdiffusive, single transition | preferential_single_condition | NL63_inactive | NL63_inactive | 0.0965 | 0.2742 | 0.0823 | 0.0909 | 19.192 | 0.1079 | 8.3262 | 1.0 | 306.0 | 64.0 | 8.0 | False | 31 | 24 |
| PF04 | multi_state | persistently immobile, long-lived, very low mobility, strongly subdiffusive, frequently switching | rare | NL63_inactive |  | 0.0306 | 0.0775 | 0.0394 | 0.0544 | 4.6888 | 0.0438 | 2.7004 | 1.0 | 115.0 | 48.0 | 8.0 | False | 18 | 18 |
| PF05 | multi_state | predominantly immobile, medium-duration, moderate mobility, subdiffusive, single transition | graded | Omicron |  | 0.0804 | 0.1049 | 0.168 | 0.1262 | 8.765 | 0.0257 | 1.5411 | 0.8333 | 300.0 | 63.0 | 8.0 | False | 15 | 15 |
| PF06 | global | persistently immobile, medium-duration, low mobility, strongly subdiffusive | preferential_single_condition | NL63_inactive | NL63_inactive | 0.0519 | 0.1394 | 0.0559 | 0.0265 | 11.2961 | 0.1277 | 4.7327 | 1.0 | 1143.0 | 74.0 | 8.0 | False | 15 | 12 |
| PF07 | global | persistently immobile, long-lived, very low mobility, strongly subdiffusive | preferential_single_condition | Wuhan | Wuhan | 0.0036 | 0.011 | 0.013 | 0.0437 | 4.0149 | 0.2431 | 2.3875 | 1.0 | 214.0 | 47.0 | 8.0 | False | 15 | 14 |
| PF08 | multi_state | predominantly free, medium-duration, high mobility, near-Brownian, single transition | universal | Wuhan | NL63_active+Omicron+Wuhan | 0.3647 | 0.2861 | 0.3771 | 0.4419 | 15.5868 | 0.0083 | 6.4567 | 1.0 | 908.0 | 74.0 | 8.0 | False | 14 | 10 |
| PF09 | multi_state | mixed-state, medium-duration, high mobility, near-Brownian, frequently switching | preferential_single_condition | NL63_active | NL63_active | 0.0477 | 0.0202 | 0.0249 | 0.0194 | 2.8308 | 0.0552 | 2.2836 | 1.0 | 66.0 | 37.0 | 8.0 | False | 11 | 10 |
| PF10 | multi_state | predominantly immobile, medium-duration, low mobility, strongly subdiffusive, single transition | graded | NL63_inactive |  | 0.1896 | 0.278 | 0.0992 | 0.0669 | 21.1113 | 0.0983 | 3.6163 | 0.9167 | 363.0 | 64.0 | 8.0 | False | 8 | 8 |
| PF11 | global | persistently immobile, medium-duration, low mobility, strongly subdiffusive | graded | NL63_inactive |  | 0.0801 | 0.1429 | 0.0445 | 0.0163 | 12.6598 | 0.1653 | 4.0565 | 1.0 | 1185.0 | 71.0 | 8.0 | False | 8 | 6 |
| PF12 | multi_state | persistently immobile, long-lived, very low mobility, strongly subdiffusive, frequently switching | rare | Wuhan |  | 0.0051 | 0.0541 | 0.0268 | 0.069 | 6.386 | 0.1747 | 3.5075 | 0.9167 | 84.0 | 35.0 | 8.0 | False | 7 | 5 |
| PF13 | multi_state | predominantly free, medium-duration, moderate mobility, near-Brownian, single transition | preferential_single_condition | Omicron | Omicron | 0.032 | 0.025 | 0.0722 | 0.0466 | 4.72 | 0.0586 | 1.9991 | 0.9167 | 115.0 | 47.0 | 8.0 | False | 6 | 6 |
| PF14 | multi_state | predominantly free, medium-duration, moderate mobility, near-Brownian, frequently switching | preferential_condition_subset | Wuhan | NL63_active+Omicron+Wuhan | 0.1351 | 0.0876 | 0.1523 | 0.1729 | 8.5294 | 0.0203 | 4.2496 | 1.0 | 348.0 | 65.0 | 8.0 | False | 6 | 5 |
| PF15 | multi_state | mixed-state, long-lived, moderate mobility, near-Brownian, frequently switching | graded | Omicron |  | 0.0339 | 0.0369 | 0.0609 | 0.0559 | 2.7051 | 0.0226 | 2.4843 | 0.9167 | 124.0 | 49.0 | 8.0 | False | 5 | 5 |
| PF16 | multi_state | predominantly free, medium-duration, moderate mobility, near-Brownian, single transition | universal | NL63_inactive | NL63_inactive | 0.4727 | 0.5369 | 0.4887 | 0.4792 | 6.4269 | 0.0009 | 1.6479 | 1.0 | 1195.0 | 77.0 | 8.0 | False | 5 | 3 |
| PF17 | multi_state | predominantly free, medium-duration, moderate mobility, near-Brownian, single transition | preferential_condition_subset | Omicron | Omicron+Wuhan | 0.1061 | 0.1019 | 0.2265 | 0.1701 | 12.4639 | 0.0406 | 3.377 | 0.9167 | 418.0 | 68.0 | 8.0 | False | 4 | 4 |
| PF18 | multi_state | predominantly free, medium-duration, moderate mobility, subdiffusive, single transition | preferential_single_condition | Omicron | Omicron | 0.0411 | 0.0221 | 0.0632 | 0.0272 | 4.114 | 0.0597 | 2.1797 | 0.9167 | 101.0 | 43.0 | 8.0 | False | 4 | 4 |
| PF19 | global | persistently immobile, medium-duration, low mobility, strongly subdiffusive | rare | NL63_inactive |  | 0.0019 | 0.005 | 0.0012 | 0.0003 | 0.4777 | 0.2566 | 2.5846 | 0.9167 | 33.0 | 25.0 | 7.0 | False | 3 | 3 |
| PF20 | multi_state | mixed-state, medium-duration, low mobility, subdiffusive, single transition | preferential_single_condition | NL63_inactive | NL63_inactive | 0.27 | 0.4378 | 0.276 | 0.1927 | 24.5155 | 0.0319 | 4.2772 | 1.0 | 722.0 | 74.0 | 8.0 | False | 3 | 3 |
| PF21 | multi_state | mixed-state, medium-duration, moderate mobility, subdiffusive, frequently switching | universal | Omicron |  | 0.1463 | 0.1759 | 0.2356 | 0.2155 | 8.9267 | 0.0117 | 5.8848 | 1.0 | 505.0 | 70.0 | 8.0 | False | 2 | 2 |
| PF22 | global | persistently immobile, medium-duration, low mobility, strongly subdiffusive | rare | NL63_inactive |  | 0.0009 | 0.0069 | 0.0029 | 0.0029 | 0.6009 | 0.1476 | 2.7338 | 1.0 | 50.0 | 32.0 | 8.0 | False | 2 | 2 |
| PF23 | global | persistently immobile, medium-duration, very low mobility, strongly subdiffusive | rare | NL63_inactive |  | 0.0017 | 0.0082 | 0.0019 | 0.0045 | 0.654 | 0.1453 | 1.9825 | 0.9167 | 57.0 | 31.0 | 8.0 | False | 1 | 1 |
| PF24 | global | persistently immobile, short-lived, low mobility, strongly subdiffusive | rare | NL63_inactive |  | 0.0008 | 0.0065 | 0.0022 | 0.001 | 0.5618 | 0.2363 | 7.015 | 1.0 | 42.0 | 27.0 | 7.0 | False | 1 | 1 |
| PF25 | global | predominantly confined, short-lived, moderate mobility, subdiffusive | rare | Omicron |  | 0.0349 | 0.041 | 0.0475 | 0.0189 | 2.8591 | 0.0352 | 13.3722 | 1.0 | 646.0 | 73.0 | 8.0 | False | 1 | 1 |
| PF26 | multi_state | predominantly confined, medium-duration, moderate mobility, subdiffusive, single transition | rare | NL63_inactive |  | 0.0502 | 0.0787 | 0.0382 | 0.0124 | 6.6315 | 0.1114 | 4.1481 | 1.0 | 109.0 | 35.0 | 8.0 | False | 1 | 1 |
| PF27 | global | persistently free, short-lived, moderate mobility, near-Brownian | graded | Omicron |  | 0.1024 | 0.0815 | 0.1517 | 0.1274 | 7.0124 | 0.0188 | 2.1703 | 0.8333 | 2075.0 | 77.0 | 8.0 | False | 1 | 1 |
| PF28 | multi_state | predominantly immobile, medium-duration, moderate mobility, subdiffusive, single transition | preferential_condition_subset | Omicron | NL63_inactive+Omicron+Wuhan | 0.0072 | 0.0312 | 0.044 | 0.031 | 3.678 | 0.0965 | 6.6923 | 1.0 | 83.0 | 32.0 | 8.0 | False | 1 | 1 |
| PF29 | global | mixed-state, medium-duration, low mobility, subdiffusive, single transition | rare | Omicron |  | 0.0294 | 0.0584 | 0.0615 | 0.0415 | 3.2022 | 0.028 | 2.4245 | 0.75 | 835.0 | 76.0 | 8.0 | False | 1 | 1 |
| PF30 | multi_state | predominantly immobile, long-lived, very low mobility, strongly subdiffusive, frequently switching | preferential_condition_subset | Wuhan | NL63_inactive+Omicron+Wuhan | 0.0 | 0.0325 | 0.0379 | 0.0561 | 5.6101 | 0.2276 | 6.022 | 1.0 | 79.0 | 32.0 | 6.0 | False | 1 | 1 |
| PF31 | multi_state | predominantly free, medium-duration, moderate mobility, near-Brownian, single transition | preferential_condition_subset | Omicron | NL63_active+Omicron+Wuhan | 0.0453 | 0.0189 | 0.0711 | 0.0485 | 5.2204 | 0.0637 | 3.0296 | 0.9167 | 120.0 | 46.0 | 8.0 | False | 1 | 1 |
| PF32 | multi_state | mixed-state, long-lived, moderate mobility, subdiffusive, frequently switching | graded | Wuhan |  | 0.0496 | 0.0616 | 0.0685 | 0.0831 | 3.3528 | 0.0123 | 1.5406 | 0.8333 | 167.0 | 50.0 | 8.0 | False | 1 | 1 |
| PF33 | multi_state | mixed-state, long-lived, moderate mobility, near-Brownian, frequently switching | universal | Wuhan |  | 0.0426 | 0.0484 | 0.0584 | 0.0631 | 2.0505 | 0.0084 | 1.0155 | 0.6667 | 133.0 | 47.0 | 8.0 | False | 1 | 1 |
| PF34 | global | persistently confined, short-lived, high mobility, subdiffusive | rare | NL63_active |  | 0.0036 | 0.0006 | 0.0014 | 0.0 | 0.3635 | 0.376 | 3.3486 | 1.0 | 24.0 | 18.0 | 4.0 | True | 1 | 1 |

## 2. Literature-informed characterisation


Published single-virus tracking describes a richer vocabulary of motion than
the four elementary DC-MSS states. Each phenotype family was matched against
that vocabulary **as an interpretative reference, not as ground truth**. No
cluster was forced into a category: a family may match several reference
behaviours, one, or none, and a family matching none is kept and marked,
because it may be an additional pattern worth investigating.

These are physical descriptions of motion. Confinement is not evidence of receptor binding, immobilisation is not evidence of successful entry, directed motion is not evidence of motor-mediated transport, and the disappearance of a particle is not evidence of internalisation.

Reference reading: Conca et al. 2025 (PMID 39976108); Christie et al. 2022
(PMID 36490345); Lin et al. 2026 (DOI 10.64898/2026.04.03.716319, preprint);
Milewska et al. 2018 (PMID 29142129); PMID 36016458; Ewers et al. 2005
(PMID 16219700); Schelhaas et al. 2008 (PMID 18773072); Helmuth et al. 2007
(PMID 17532228); DeepSPT 2025 (DOI 10.1038/s41592-025-02665-8).


### Which reference behaviours the data support


| reference_behaviour | n_families_matched | assessable | measurements_used | measurements_missing | families |
|---|---|---|---|---|---|
| persistent immobilisation | 8 | True | time_frac_immobile; longest_run_fraction; immobile_dwell_max_s; final_state |  | PF06;PF07;PF11;PF12;PF19;PF22;PF23;PF24 |
| directional reversals | 7 | True | n_immediate_reversals; rate_immediate_reversals_per_s; displacement_autocorr_normalized | segment_direction_angles | PF04;PF12;PF14;PF15;PF21;PF30;PF32 |
| slow free diffusion | 6 | True | time_frac_free; free_D_gap_aware_time_weighted; alpha_nonnegative |  | PF13;PF14;PF17;PF18;PF27;PF31 |
| rapid free diffusion | 4 | True | time_frac_free; free_D_gap_aware_time_weighted; alpha_nonnegative |  | PF01;PF02;PF08;PF16 |
| loose confinement | 3 | True | time_frac_confined; radius_gyration_um | confinement_radius | PF25;PF26;PF34 |
| progressive immobilisation | 2 | True | half_change_frac_immobile; early_half_frac_immobile; late_half_frac_immobile; final_state; time_to_first_immobile_s |  | PF18;PF28 |
| repeated trapping and release | 2 | True | immobile_n_runs; n_toward_immobile; n_away_immobile; immobile_dwell_median_s |  | PF04;PF12 |
| complex multiphase trajectory | 2 | True | n_distinct_states; n_state_runs; trajectory_complexity_index; transition_entropy |  | PF32;PF33 |
| progressive confinement | 1 | True | half_change_frac_confined; early_half_frac_confined; late_half_frac_confined; half_mobility_change_normalized | confinement_radius | PF08 |
| release-like mobility transition | 1 | True | half_change_frac_immobile; rate_away_immobile_per_s; D100_early; D100_late; starts_immobile |  | PF13 |
| tight confinement | 0 | True | time_frac_confined; radius_gyration_um; confined_D_gap_aware_time_weighted | confinement_radius |  |
| intermittent / hop-like motion | 0 | True | immobile_n_runs; free_n_runs; switching_rate_per_s; dwell_median_s | hop_displacement |  |
| drifting confinement | 0 | False |  | confinement_centre_drift; confinement_radius |  |
| anisotropic linear diffusion | 0 | True | asymmetry_wagner; alpha_nonnegative; time_frac_directed | anisotropy_axis_stability; segment_direction_angles |  |
| persistent directed motion | 0 | True | time_frac_directed; displacement_autocorr_normalized; directed_dwell_max_s | segment_direction_angles |  |
| stop-and-go directional motion | 0 | True | directed_n_runs; immobile_n_runs; confined_n_runs; directed_dwell_median_s | duty_cycle; segment_direction_angles |  |

`assessable = False` means the decisive measurement does not exist in this
project, so the behaviour can neither be confirmed nor excluded. That is
different from `n_families_matched = 0` with `assessable = True`, which means
the measurements exist and no selected family met the criteria.

**Not assessable at all with the current descriptors.** Drifting confinement
requires the displacement of the *centre* of a confined segment over time; we
compute only whole-trajectory radius of gyration, which cannot separate a
drifting confinement zone from a larger static one.

**Assessable but weakly.** Directional reversals and anisotropic linear
diffusion are currently called from state-transition structure and from
whole-trajectory asymmetry rather than from geometry; per-segment heading
angles would make both calls direct. Stop-and-go directional motion would
benefit from an explicit moving/stationary duty cycle, and hop-like motion
from the displacement accumulated between successive immobile periods.

### Useful additional descriptors

For a future extraction round (**not** launched here):

| descriptor | would resolve |
|---|---|
| displacement of the confinement centre per confined segment | drifting versus static confinement |
| MSD-plateau confinement radius per segment | tight versus loose confinement, independently of trajectory length |
| per-segment heading and inter-segment turning angle | directional reversals, persistent directed motion, anisotropy |
| displacement between successive immobile periods | hop diffusion versus generic intermittency |
| moving/stationary duty cycle within a directed phase | quantitative stop-and-go |
| stability of the principal axis of displacement | anisotropic linear diffusion versus a merely elongated path |

### Phenotypes that match no reference behaviour


6 of 34 families match none of the reference behaviours. They are retained, not discarded. Most are mixed-state or partially-immobile patterns that fall between the published categories.


| phenotype_family_id | analysis | descriptive_motion_label | phenotype_category | top_condition | preferred_conditions | prevalence_range_pp | n_trajectories |
|---|---|---|---|---|---|---|---|
| PF03 | multi_state | predominantly immobile, long-lived, low mobility, strongly subdiffusive, single transition | preferential_single_condition | NL63_inactive | NL63_inactive | 19.192 | 306.0 |
| PF05 | multi_state | predominantly immobile, medium-duration, moderate mobility, subdiffusive, single transition | graded | Omicron |  | 8.765 | 300.0 |
| PF09 | multi_state | mixed-state, medium-duration, high mobility, near-Brownian, frequently switching | preferential_single_condition | NL63_active | NL63_active | 2.8308 | 66.0 |
| PF10 | multi_state | predominantly immobile, medium-duration, low mobility, strongly subdiffusive, single transition | graded | NL63_inactive |  | 21.1113 | 363.0 |
| PF20 | multi_state | mixed-state, medium-duration, low mobility, subdiffusive, single transition | preferential_single_condition | NL63_inactive | NL63_inactive | 24.5155 | 722.0 |
| PF29 | global | mixed-state, medium-duration, low mobility, subdiffusive, single transition | rare | Omicron |  | 3.2022 | 835.0 |

### Naming evidence, family by family

For every family: which measurements support the name, and which measurements are missing.


| phenotype_family_id | phenotype_name | reference_behaviours | naming_evidence | supporting_measurements | missing_measurements |
|---|---|---|---|---|---|
| PF01 | rapid free diffusion | rapid free diffusion | rapid free diffusion: free occupancy 1.00, free-state D 1.49 um^2/s, alpha 1.05 | alpha_nonnegative; free_D_gap_aware_time_weighted; time_frac_free | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF02 | rapid free diffusion | rapid free diffusion | rapid free diffusion: free occupancy 0.61, free-state D 1.15 um^2/s, alpha 1.01 | alpha_nonnegative; free_D_gap_aware_time_weighted; time_frac_free | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF03 | unclassified motion pattern |  |  |  | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF04 | repeated trapping and release (+1 further reference behaviours) | repeated trapping and release; directional reversals | repeated trapping and release: 2 separate immobile runs, 1 entries into and 1 exits from the immobile state | directional reversals: 1 immediate state reversals (0.07/s); displacement autocorrelation -0.423 | displacement_autocorr_normalized; immobile_dwell_median_s; immobile_n_runs; n_away_immobile; n_immediate_reversals; n_toward_immobile; rate_immediate_reversals_per_s | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration); segment_direction_angles (per-segment heading and the angle between consecutive headings (needed to call directional reversals from geometry rather than from state transitions)) |
| PF05 | unclassified motion pattern |  |  |  | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF06 | persistent immobilisation | persistent immobilisation | persistent immobilisation: immobile occupancy 1.00, longest single run 1.00 of the trajectory, longest immobile dwell 1.76 s | final_state; immobile_dwell_max_s; longest_run_fraction; time_frac_immobile | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF07 | persistent immobilisation | persistent immobilisation | persistent immobilisation: immobile occupancy 1.00, longest single run 1.00 of the trajectory, longest immobile dwell 26.04 s | final_state; immobile_dwell_max_s; longest_run_fraction; time_frac_immobile | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF08 | rapid free diffusion (+1 further reference behaviours) | rapid free diffusion; progressive confinement | rapid free diffusion: free occupancy 0.61, free-state D 1.17 um^2/s, alpha 1.02 | progressive confinement: confined fraction rises from 0.00 (first half) to 0.41 (second half); normalised mobility change +0.005 | alpha_nonnegative; early_half_frac_confined; free_D_gap_aware_time_weighted; half_change_frac_confined; half_mobility_change_normalized; late_half_frac_confined; time_frac_free | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF09 | unclassified motion pattern |  |  |  | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF10 | unclassified motion pattern |  |  |  | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF11 | persistent immobilisation | persistent immobilisation | persistent immobilisation: immobile occupancy 1.00, longest single run 1.00 of the trajectory, longest immobile dwell 1.31 s | final_state; immobile_dwell_max_s; longest_run_fraction; time_frac_immobile | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF12 | persistent immobilisation (+2 further reference behaviours) | persistent immobilisation; repeated trapping and release; directional reversals | persistent immobilisation: immobile occupancy 0.97, longest single run 0.75 of the trajectory, longest immobile dwell 27.32 s | repeated trapping and release: 2 separate immobile runs, 1 entries into and 1 exits from the immobile state | directional reversals: 1 immediate state reversals (0.02/s); displacement autocorrelation -0.412 | displacement_autocorr_normalized; final_state; immobile_dwell_max_s; immobile_dwell_median_s; immobile_n_runs; longest_run_fraction; n_away_immobile; n_immediate_reversals; n_toward_immobile; rate_immediate_reversals_per_s; time_frac_immobile | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration); segment_direction_angles (per-segment heading and the angle between consecutive headings (needed to call directional reversals from geometry rather than from state transitions)) |
| PF13 | slow free diffusion (+1 further reference behaviours) | slow free diffusion; release-like mobility transition | slow free diffusion: free occupancy 0.61, free-state D 0.81 um^2/s, alpha 0.81 | release-like mobility transition: immobile fraction falls from 0.77 to 0.00; away-from-immobile rate 0.46/s; D100 0.679 -> 0.791; starts immobile in 1.00 of members | D100_early; D100_late; alpha_nonnegative; free_D_gap_aware_time_weighted; half_change_frac_immobile; rate_away_immobile_per_s; starts_immobile; time_frac_free | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF14 | slow free diffusion (+1 further reference behaviours) | slow free diffusion; directional reversals | slow free diffusion: free occupancy 0.71, free-state D 0.91 um^2/s, alpha 0.98 | directional reversals: 1 immediate state reversals (0.28/s); displacement autocorrelation +0.059 | alpha_nonnegative; displacement_autocorr_normalized; free_D_gap_aware_time_weighted; n_immediate_reversals; rate_immediate_reversals_per_s; time_frac_free | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration); segment_direction_angles (per-segment heading and the angle between consecutive headings (needed to call directional reversals from geometry rather than from state transitions)) |
| PF15 | directional reversals | directional reversals | directional reversals: 1 immediate state reversals (0.11/s); displacement autocorrelation -0.036 | displacement_autocorr_normalized; n_immediate_reversals; rate_immediate_reversals_per_s | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration); segment_direction_angles (per-segment heading and the angle between consecutive headings (needed to call directional reversals from geometry rather than from state transitions)) |
| PF16 | rapid free diffusion | rapid free diffusion | rapid free diffusion: free occupancy 0.54, free-state D 1.05 um^2/s, alpha 0.91 | alpha_nonnegative; free_D_gap_aware_time_weighted; time_frac_free | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF17 | slow free diffusion | slow free diffusion | slow free diffusion: free occupancy 0.53, free-state D 0.72 um^2/s, alpha 0.81 | alpha_nonnegative; free_D_gap_aware_time_weighted; time_frac_free | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF18 | slow free diffusion (+1 further reference behaviours) | slow free diffusion; progressive immobilisation | slow free diffusion: free occupancy 0.52, free-state D 0.66 um^2/s, alpha 0.75 | progressive immobilisation: immobile fraction rises from 0.03 to 0.85; modal final state 'immobile' | alpha_nonnegative; early_half_frac_immobile; final_state; free_D_gap_aware_time_weighted; half_change_frac_immobile; late_half_frac_immobile; time_frac_free; time_to_first_immobile_s | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF19 | persistent immobilisation | persistent immobilisation | persistent immobilisation: immobile occupancy 1.00, longest single run 1.00 of the trajectory, longest immobile dwell 1.93 s | final_state; immobile_dwell_max_s; longest_run_fraction; time_frac_immobile | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF20 | unclassified motion pattern |  |  |  | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF21 | directional reversals | directional reversals | directional reversals: 1 immediate state reversals (0.03/s); displacement autocorrelation -0.085 | displacement_autocorr_normalized; n_immediate_reversals; rate_immediate_reversals_per_s | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration); segment_direction_angles (per-segment heading and the angle between consecutive headings (needed to call directional reversals from geometry rather than from state transitions)) |
| PF22 | persistent immobilisation | persistent immobilisation | persistent immobilisation: immobile occupancy 1.00, longest single run 1.00 of the trajectory, longest immobile dwell 2.40 s | final_state; immobile_dwell_max_s; longest_run_fraction; time_frac_immobile | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF23 | persistent immobilisation | persistent immobilisation | persistent immobilisation: immobile occupancy 1.00, longest single run 1.00 of the trajectory, longest immobile dwell 2.91 s | final_state; immobile_dwell_max_s; longest_run_fraction; time_frac_immobile | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF24 | persistent immobilisation | persistent immobilisation | persistent immobilisation: immobile occupancy 1.00, longest single run 1.00 of the trajectory, longest immobile dwell 1.38 s | final_state; immobile_dwell_max_s; longest_run_fraction; time_frac_immobile | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF25 | loose confinement | loose confinement | loose confinement: confined occupancy 0.68, radius of gyration 0.531 um | radius_gyration_um; time_frac_confined | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF26 | loose confinement | loose confinement | loose confinement: confined occupancy 0.51, radius of gyration 0.594 um | radius_gyration_um; time_frac_confined | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF27 | slow free diffusion | slow free diffusion | slow free diffusion: free occupancy 1.00, free-state D 0.89 um^2/s, alpha 0.87 | alpha_nonnegative; free_D_gap_aware_time_weighted; time_frac_free | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF28 | progressive immobilisation | progressive immobilisation | progressive immobilisation: immobile fraction rises from 0.08 to 1.00; modal final state 'immobile' | early_half_frac_immobile; final_state; half_change_frac_immobile; late_half_frac_immobile; time_to_first_immobile_s | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF29 | unclassified motion pattern |  |  |  | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF30 | directional reversals | directional reversals | directional reversals: 1 immediate state reversals (0.02/s); displacement autocorrelation -0.306 | displacement_autocorr_normalized; n_immediate_reversals; rate_immediate_reversals_per_s | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration); segment_direction_angles (per-segment heading and the angle between consecutive headings (needed to call directional reversals from geometry rather than from state transitions)) |
| PF31 | slow free diffusion | slow free diffusion | slow free diffusion: free occupancy 0.63, free-state D 0.81 um^2/s, alpha 0.92 | alpha_nonnegative; free_D_gap_aware_time_weighted; time_frac_free | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF32 | directional reversals (+1 further reference behaviours) | directional reversals; complex multiphase trajectory | directional reversals: 1 immediate state reversals (0.08/s); displacement autocorrelation -0.124 | complex multiphase trajectory: 3 distinct states in 3 runs, complexity index 1.98 | displacement_autocorr_normalized; n_distinct_states; n_immediate_reversals; n_state_runs; rate_immediate_reversals_per_s; trajectory_complexity_index; transition_entropy | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration); segment_direction_angles (per-segment heading and the angle between consecutive headings (needed to call directional reversals from geometry rather than from state transitions)) |
| PF33 | complex multiphase trajectory | complex multiphase trajectory | complex multiphase trajectory: 3 distinct states in 3 runs, complexity index 1.87 | n_distinct_states; n_state_runs; trajectory_complexity_index; transition_entropy | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |
| PF34 | loose confinement | loose confinement | loose confinement: confined occupancy 1.00, radius of gyration 0.650 um | radius_gyration_um; time_frac_confined | confinement_centre_drift (displacement of the centre of a confined segment over time (needed to separate drifting confinement from static confinement)); confinement_radius (MSD-plateau confinement radius per confined segment, as distinct from the whole-trajectory radius of gyration) |

## 3. Motion profiles

A phenotype's identity is its motion. Families were grouped on membership overlap **and** motion profile, never on biological prevalence alone.


**Physical descriptors**

![physical](../figures/profile_heatmap_physical.png)


**Motion-state occupancy**

![state](../figures/profile_heatmap_state_occupancy.png)


**Temporal transition structure**

![temporal](../figures/profile_heatmap_temporal.png)


## 4. Well-level evidence

Every point is one well. A difference that is not visible between wells is not a biological difference.


![well prevalence](../figures/well_prevalence.png)


## 5. Technical quality and reliability


![technical](../figures/technical_quality_summary.png)


1 of 34 families are technically flagged (short, gappy or badly fitted trajectories). They are kept in the catalogue and marked, not deleted.


| phenotype_family_id | descriptive_motion_label | technical_quality_reason | top_condition | prevalence_range_pp |
|---|---|---|---|---|
| PF34 | persistently confined, short-lived, high mobility, subdiffusive | short_trajectories | NL63_active | 0.3635 |

## 6. Representative trajectories

Members were chosen to span the distance-to-centroid distribution, so these are typical members rather than the most photogenic ones.


![gallery](../figures/representative_trajectory_gallery.png)


## 7. Most informative complete clustering models

No single model is selected. These are the partitions that appear on the first Pareto front of several complementary criteria. A model never scores higher merely for having more clusters; in ranking `M2_parsimonious_coverage` the cluster count is an objective to be minimised.


| family | model_id | analysis | representation | algorithm | k | n_rankings | rankings | n_families_covered | n_clusters_evaluated | median_silhouette | frac_clusters_clean | median_prevalence_range_pp | internal_profile_redundancy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FULL | ms__F2__gmm__k10 | multi_state | F2 | gmm | 10.0 | 3 | M1_family_coverage+M2_parsimonious_coverage+M5_technically_clean | 3.0 | 10 | 0.3035 | 1.0 | 5.9279 | 0.447 |
| S24 | F1__kmeans__k9 | global | F1 | kmeans | 9.0 | 3 | M1_family_coverage+M2_parsimonious_coverage+M5_technically_clean | 3.0 | 9 | 0.2861 | 1.0 | 4.787 | 0.5121 |
| S24 | ms__F2__gmm__k3 | multi_state | F2 | gmm | 3.0 | 3 | M1_family_coverage+M3_biological_differentiation+M5_technically_clean | 2.0 | 3 | 0.535 | 1.0 | 19.2711 | 0.6907 |
| FULL | F1__gmm__k2 | global | F1 | gmm | 2.0 | 2 | M2_parsimonious_coverage+M3_biological_differentiation | 2.0 | 2 | 0.4943 | 1.0 | 17.8593 | 1.0 |
| S24 | F1+F3__gmm__k3 | global | F1+F3 | gmm | 3.0 | 2 | M3_biological_differentiation+M5_technically_clean | 1.0 | 3 | 0.3933 | 1.0 | 10.7271 | 0.481 |
| FULL | ms__F1F2__kmeans__k2 | multi_state | F1F2 | kmeans | 2.0 | 1 | M2_parsimonious_coverage | 2.0 | 2 | 0.4087 | 1.0 | 24.4379 | 1.0 |
| FULL | ms__F3__gmm__k2 | multi_state | F3 | gmm | 2.0 | 1 | M2_parsimonious_coverage | 2.0 | 2 | 0.1616 | 1.0 | 6.4269 | 1.0 |
| FULL | ms__T__kmeans__k2 | multi_state | T | kmeans | 2.0 | 1 | M2_parsimonious_coverage | 2.0 | 2 | 0.1921 | 1.0 | 3.5456 | 1.0 |
| S24 | F1+F3__kmeans__k2 | global | F1+F3 | kmeans | 2.0 | 1 | M2_parsimonious_coverage | 2.0 | 2 | 0.4591 | 1.0 | 16.7142 | 1.0 |
| S24 | F1__gmm__k7 | global | F1 | gmm | 7.0 | 1 | M5_technically_clean | 2.0 | 7 | 0.2842 | 1.0 | 5.0541 | 0.5192 |
| S24 | ms__F1__gmm__k2 | multi_state | F1 | gmm | 2.0 | 1 | M3_biological_differentiation | 2.0 | 2 | 0.4295 | 1.0 | 24.5155 | 1.0 |
| S24 | ms__TF2__kmeans__k2 | multi_state | TF2 | kmeans | 2.0 | 1 | M3_biological_differentiation | 2.0 | 2 | 0.3015 | 1.0 | 24.0621 | 1.0 |
| FULL | F2+F3__kmeans__k4 | global | F2+F3 | kmeans | 4.0 | 1 | M4_internally_distinct | 1.0 | 4 | 0.6179 | 1.0 | 6.0139 | 0.3013 |
| FULL | F2__kmeans__k4 | global | F2 | kmeans | 4.0 | 1 | M4_internally_distinct | 1.0 | 4 | 0.7375 | 1.0 | 7.0674 | 0.3056 |
| FULL | ms__F1__kmeans__k3 | multi_state | F1 | kmeans | 3.0 | 1 | M3_biological_differentiation | 1.0 | 3 | 0.3843 | 1.0 | 20.7342 | 0.4632 |
| S24 | F2+F3__kmeans__k4 | global | F2+F3 | kmeans | 4.0 | 1 | M4_internally_distinct | 1.0 | 4 | 0.6141 | 1.0 | 6.0912 | 0.2977 |
| S24 | F2__kmeans__k10 | global | F2 | kmeans | 10.0 | 1 | M5_technically_clean | 1.0 | 10 | 0.492 | 0.8 | 5.1917 | 0.4032 |
| S24 | F3__gmm__k3 | global | F3 | gmm | 3.0 | 1 | M3_biological_differentiation | 1.0 | 3 | 0.5007 | 1.0 | 10.7271 | 0.4809 |
| S24 | ms__F2__kmeans__k6 | multi_state | F2 | kmeans | 6.0 | 1 | M1_family_coverage | 1.0 | 6 | 0.5635 | 1.0 | 8.7436 | 0.4325 |
| S24 | ms__F3__kmeans__k2 | multi_state | F3 | kmeans | 2.0 | 1 | M5_technically_clean | 1.0 | 2 | 0.185 | 1.0 | 15.8549 | 1.0 |

## 8. How the candidates were selected

Seven complementary strategies, each with its own Pareto fronts. The objectives are never collapsed into a single weighted score, and per-strategy diversity caps prevent one condition, representation, algorithm or model from flooding the shortlist.


| strategy | analysis | n_candidates | n_models | n_representations | n_algorithms | n_families | n_top_conditions | median_range_pp |
|---|---|---|---|---|---|---|---|---|
| S1_common_preferential | global | 24 | 19 | 4 | 3 | 2 | 4 | 15.7057 |
| S1_common_preferential | multi_state | 39 | 27 | 8 | 3 | 2 | 4 | 19.8456 |
| S2_rare_enriched | global | 31 | 23 | 6 | 3 | 2 | 4 | 3.0051 |
| S2_rare_enriched | multi_state | 43 | 36 | 8 | 3 | 2 | 4 | 4.6888 |
| S3_apparently_condition_specific | multi_state | 1 | 1 | 1 | 1 | 1 | 1 | 2.7822 |
| S4_shared_by_subset | global | 24 | 20 | 5 | 3 | 2 | 3 | 15.7057 |
| S4_shared_by_subset | multi_state | 36 | 27 | 8 | 2 | 2 | 4 | 18.4217 |
| S5_universal_reliable | global | 39 | 28 | 7 | 3 | 2 | 3 | 10.2522 |
| S5_universal_reliable | multi_state | 25 | 15 | 6 | 2 | 2 | 4 | 6.2716 |
| S6_reproducible_pattern | global | 46 | 38 | 7 | 3 | 2 | 4 | 9.8003 |
| S6_reproducible_pattern | multi_state | 61 | 49 | 7 | 3 | 2 | 4 | 7.1861 |
| S7_multistate_temporal | multi_state | 28 | 19 | 6 | 2 | 2 | 2 | 19.835 |

## 9. Sensitivity of the family structure

Families are connected components of a graph whose edges require both membership overlap (Jaccard, or asymmetric containment so that one coarse phenotype may correspond to several finer subclusters) and motion-profile agreement.


| jaccard_threshold | n_families | largest_family | n_singletons | median_family_size |
|---|---|---|---|---|
| 0.4 | 31 | 71 | 9 | 4.0 |
| 0.5 | 34 | 69 | 12 | 4.0 |
| 0.6 | 43 | 54 | 13 | 3.0 |
| 0.7 | 59 | 47 | 21 | 3.0 |

The catalogue uses Jaccard 0.5.


## 10. Evaluation populations

Populations are never merged. A comparison that is confounded is evaluated and flagged, not silently presented as controlled.


| population | label | matched | Calu-3 | LLC | NL63_active | NL63_inactive | Omicron | Wuhan |
|---|---|---|---|---|---|---|---|---|
| P1_Calu3_D1_S24 | Calu-3, day 1, 23.9 ms (primary) | True | 0.0 | 0.0 | 22.0 | 24.0 | 23.0 | 9.0 |
| P2_Calu3_D1_S24_t0 | Calu-3, day 1, 23.9 ms, t0 only | True | 0.0 | 0.0 | 18.0 | 20.0 | 19.0 | 5.0 |
| P3_Calu3_D2_all_settings | Calu-3, day 2, all settings (CONFOUNDED) | False | 0.0 | 0.0 | 24.0 | 24.0 | 24.0 | 24.0 |
| P4a_Calu3_D2_S24 | Calu-3, day 2, 23.9 ms | True | 0.0 | 0.0 | 3.0 | 24.0 | 0.0 | 24.0 |
| P4b_Calu3_D2_S20 | Calu-3, day 2, 20.0 ms | True | 0.0 | 0.0 | 21.0 | 0.0 | 24.0 | 0.0 |
| P5_LLC_D1_S20_t0 | LLC-MK2, day 1, 20.0 ms, t0 | True | 0.0 | 0.0 | 19.0 | 20.0 | 0.0 | 29.0 |
| P5b_LLC_D1_S20 | LLC-MK2, day 1, 20.0 ms, all windows | False | 0.0 | 0.0 | 23.0 | 24.0 | 0.0 | 41.0 |
| P6_crosscell_S20_NL63act | Calu-3 vs LLC-MK2 at 20.0 ms, NL63-active (CONFOUNDED) | False | 21.0 | 23.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**Notes on each population**


- **P1_Calu3_D1_S24** â€” Calu-3, day 1, 23.9 ms (primary) (matched). Primary evaluation population: one cell line, one session, one acquisition setting, all four viral conditions. Caveat: the two Wuhan wells differ in acquisition window (W1 = 30 min, W2 = t0) whereas the other three conditions contribute both windows.

- **P2_Calu3_D1_S24_t0** â€” Calu-3, day 1, 23.9 ms, t0 only (matched). Also matched on acquisition window. Wuhan collapses to a SINGLE well here, so within-condition well variability is undefined for Wuhan and is reported as missing, never as zero.

- **P3_Calu3_D2_all_settings** â€” Calu-3, day 2, all settings (CONFOUNDED) (CONFOUNDED). ACQUISITION-CONFOUNDED. On day 2 each condition was acquired at a different setting (NL63-active and Omicron at S20, NL63-inactive and Wuhan at S24). A prevalence difference here cannot be separated from an acquisition difference.

- **P4a_Calu3_D2_S24** â€” Calu-3, day 2, 23.9 ms (matched). Matched, but Omicron is absent entirely and NL63-active is a single well (3 movies, 262 trajectories).

- **P4b_Calu3_D2_S20** â€” Calu-3, day 2, 20.0 ms (matched). Matched, but only NL63-active and Omicron are present.

- **P5_LLC_D1_S20_t0** â€” LLC-MK2, day 1, 20.0 ms, t0 (matched). Clean within-cell-line population: one session, one setting, one window, three conditions (Wuhan, NL63-active, NL63-inactive) with 3/2/2 wells. Omicron was not used on LLC-MK2.

- **P5b_LLC_D1_S20** â€” LLC-MK2, day 1, 20.0 ms, all windows (CONFOUNDED). Window composition differs between conditions (Wuhan also contributes a 60 min window), so window and condition are partially confounded.

- **P6_crosscell_S20_NL63act** â€” Calu-3 vs LLC-MK2 at 20.0 ms, NL63-active (CONFOUNDED) (CONFOUNDED). CELL LINE IS CONFOUNDED WITH SESSION: all LLC-MK2 data are from day 1 and all Calu-3 S20 data are from day 2. NL63-active is the only condition shared at a common acquisition setting.


## 11. Limitations


These discoveries are exploratory.

- **Replication is limited.** Most conditions contribute two wells on the
  primary population; Wuhan contributes two wells that differ in acquisition
  window, and only one if the window is also matched. Well-level variability
  is reported for every phenotype, and where it cannot be estimated it is
  flagged as undefined rather than set to zero.
- **Many candidates were examined.** Thousands of clusters were screened by
  seven strategies. No multiplicity correction can make a selected candidate
  into a validated finding.
- **The models are not independent.** They share descriptors, preprocessing
  and trajectories. Recurrence of a phenotype across models is expected.
- **Acquisition is confounded in several places**, and this is stated on every
  table that uses such a population: cell line with session, Omicron day 2
  with acquisition setting, and on day 2 each condition with its own setting.
- **An observed zero is an observed zero.** No phenotype is claimed to be
  biologically absent from a condition because no trajectory was assigned to
  it; the sampling of the depleted condition is reported alongside.
- **No molecular mechanism is claimed.** The descriptive labels describe
  measured motion, not interaction chemistry.
- **Unavailable robustness is not demonstrated robustness.** Where a
  reproducibility or acquisition-sensitivity measurement does not exist, it is
  reported as missing.

## 12. Prepared, not executed

The catalogue and the model shortlist are in a form suitable for held-out S20
projection (the fitted preprocessing, PCA and clustering objects of both
families are saved) and for targeted stability testing of the representative
clusters. Neither analysis has been run.
