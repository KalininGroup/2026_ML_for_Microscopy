# What the brass demonstration establishes

The experiment asks where an operator should look next. A high survey score proposes a measurement. It cannot certify what the measurement will find. The results here describe one previously inspected brass specimen.

## Frozen request

The planner selects three target hypotheses and two diagnostic regions on a 90 × 90 grid. Each region is a radius-three disk of 29 native EDS pixels. Coordinates are zero-based (column, row). All five disks have 29 valid spectra. The EDS-only report requires at least 80% valid coverage, at least 80% assigned among valid pixels, and at least 50% higher-Cu assignments among assigned pixels. The mixture labels are based on relative Cu and Zn net signals. Concentration and phase identity remain uncalibrated.

| ROI | Role | Assigned / valid | Higher Cu / assigned | Common AFM support | What to check next |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | Target | 26/29 | 26/26 | 6/29 | Verify coordinates and acquire AFM coverage |
| 2 | Target | 25/29 | 24/25 | 0/29 | Verify coordinates and acquire AFM coverage |
| 3 | Target | 26/29 | 25/26 | 29/29 | Resolve registration before interpreting relief |
| 4 | Exploration | 21/29 | 21/21 | 1/29 | Review the unassigned spectra |
| 5 | Exploration | 0/29 | Undefined | 29/29 | Investigate low yield before assigning chemistry |

**Why the joint result is zero.** For ROI 3, the coarse AFM P95–P5 range was 15.44 nm with the saved placement and 43.04 nm after a historical (+1.62, −0.23) µm offset. The exploratory 31.45 nm screen changes outcome. Neither placement has independent registration validation. No target cleared both screens under both placements. Native-scale roughness still requires a suitable AFM measurement.

**Which comparison applies?** The team's separate EDS-only control analysis reported three of three targets supported for both Pigeon and chemistry-only selection, zero for bright BSD and two for dark BSD. The random mean was 1.048 of three over 1,000 draws on 2,697 eligible centers. These descriptive controls were computed outside this source snapshot. The included measurement benchmark uses a different, joint endpoint and five visits on 1,634 eligible centers. Its counts cannot reproduce the three-visit comparison.

## Remaining scientific risks

1. Spatial out-of-fold scores come from one specimen with globally derived mixture labels. Parts of an ROI may share training information. Independent performance needs spatial buffers around held-out ROIs, training-only preprocessing and fresh specimens.
2. Background selection and low yield affect assignments. An earlier seven-variant Zn sideband analysis found assignment changes in 562 of 7,695 eligible pixels. No direct nominal class reversal was observed. Synthetic stress tests also flagged possible mixture non-monotonicity and false inclusion detection. These remain review items.
3. The separate exploratory audit reported 12 passes and eight expected failures. It also questioned pooled AUC, policy sensitivity to score transformations, missing pixels and runtime warning suppression. Those tests are separate from this release suite. A green software suite cannot close those issues.
4. Four-quadrant BSD geometry uses normalized differences, integration and AFM-fitted coefficients. Opposite-half correlations of about 0.54 and 0.72 on brass describe a preliminary comparison. Alignment and spatial dependence limit interpretation. Polymer correlations were near zero. Wire geometry was not evaluated.
5. The polymer and wire routines use native contrast heuristics. FIRE signals do not quantify modulus. Elemental maps cannot establish superconducting performance. The survey wire field has no AFM. Human review is required throughout.

A prospective test should lock the policy, verify coordinate units and independent landmarks, then compare matched budgets on unseen fields while recording time, dose, missing evidence and native AFM measurements.
