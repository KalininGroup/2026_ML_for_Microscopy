# The matched comparison on 63 public practice instruments

**Measured advantage.** At a fixed 102 images per microscope, a two-feature correction reduced the gun deflector's mean absolute axial position error by **23.0%** relative to a displacement regression. It improved the 52-property score on 51 of 63 instruments. Height error decreased on 42, tied on two and increased on 19. Score wins and position wins answer different questions.

**Decision.** Keep the already metered full correction as the reference implementation. The prespecified test of its incremental value over displacement passed. The evidence does not establish a preference over every alternative or justify automatic acceptance of narrow uncertainty estimates.

## What changed

Each comparison starts from one measured set of simulated images per column. The fitted camera correction uses spot displacement and root-mean-square spot radius. A physical model converts the corrected observation into position, gain and rotation. Both regression variants use their own training-derived uncertainty scales. The choice to include additional current residuals can also depend on the fitted state. Attribute the observed increment to **adding radius and the associated calibration**.

| Estimator | Mean practice score | Axial MAE (mm) | All 52 inside ±2 SD | False tight claims |
|---|---:|---:|---:|---:|
| Original solver | 0.955803 | 1.503 | 27/63 | 10/2,204 |
| Physical fit, residual scale 4 | 0.958897 | 1.071 | 27/63 | 11/2,235 |
| Physical fit, scale 0.5 | 0.954243 | 1.840 | 28/63 | 11/2,235 |
| Fixed offset, scale 1 | 0.961931 | 0.700 | 23/63 | 19/2,295 |
| Fixed offset, scale 0.5 | 0.961421 | 0.798 | 24/63 | 16/2,289 |
| Displacement regression | 0.963000 | 0.582 | 25/63 | 18/2,295 |
| Radius and displacement without the extra current term | 0.963982 | 0.452 | 26/63 | 15/2,297 |
| Full correction | **0.964122** | **0.448** | **26/63** | **15/2,297** |

[Source means and counts](../evidence/recovery/assessment/summary.csv) · [Paired differences](../evidence/recovery/assessment/contrasts.csv) · [Full figure](figures/paired63.svg). MAE is mean absolute error. The [method note](METHODS.md) explains residual scales, current screening and the common upstream calibration. A physical fit in this table omits the learned radial correction. All methods retain a calibrated upstream source fit.

## Which comparisons held up?

Positive differences favor the full method. For position the difference is the comparator's MAE minus full MAE. Brackets are descriptive paired percentile intervals from 100,000 resamples of 63 whole instruments, conditional on the frozen model and this practice panel. The best-of-seven analysis chooses the best comparator again in each draw. Endpoints are rounded from the reported contrasts. Calculations use unrounded means.

| Comparison with the full method | Score gain [95% interval] | Axial error reduction (mm) [95% interval] |
|---|---:|---:|
| Original solver | +0.008318 [0.006360, 0.010186] | 1.055 [0.725, 1.381] |
| Strongest physical fit | +0.005225 [0.003479, 0.006911] | 0.623 [0.345, 0.901] |
| Strongest fixed offset | +0.002191 [0.001359, 0.003150] | 0.252 [0.144, 0.368] |
| Displacement regression | **+0.001121 [0.000658, 0.001669]** | **0.134 [0.079, 0.196]** |
| No extra current term | +0.000140 [−0.000027, 0.000297] | 0.004 [−0.015, 0.021] |

1. **Passed against displacement.** The mean score gain had to reach 0.0005. Both score gain and axial error reduction required positive lower endpoints.
2. **Added gun current remained inconclusive.** Neither lower endpoint was positive against the same two-feature correction without this term. The full fit used the optional term on 48 columns. All eight methods use current in the underlying source estimation.
3. **Failed the stricter selection rule.** The best-of-seven score gain also had a negative lower endpoint. The full fit gained one fully covered column and lost none against displacement, with no new errors above 5 mm or fit failures. It removed four false tight declarations but introduced one. The rule forbids even one newly false claim, regardless of the net change. This is an internal scientific test. It does not determine contest eligibility.

[Paired adverse events](../evidence/recovery/assessment/adverse.csv) · [Prespecified decisions](../evidence/recovery/assessment/decision.json) · [Coverage and abstention](UNCERTAINTY.md).

## How can the location gain be large when the score gain is small?

Only three of 52 properties could change. As a post hoc accounting check, subtract the two methods' average component scores for each property and divide by 52. Versus displacement, the axial coordinate contributes +0.00094915 (84.6% of the net gain), gain calibration contributes +0.00017233 and rotation contributes about −0.000000001. These sum to +0.00112149 before rounding. The other 49 contributions are zero. This arithmetic allocates score changes to outputs. It does not isolate independent causal effects of the input features.

[Component means](../evidence/recovery/assessment/properties.csv) · [Reconstructed contributions](data/effects63.csv) · [Check](check63.py).

## What three-column scoring can change

The challenge averages the numerical score on three hidden instruments per level. On this fixed panel the 63-choose-3 enumeration has **39,711** distinct triples, with each instrument appearing in **1,891**. The full method was strictly first on **22,886/39,711 (57.63%)** among all eight, with zero shared firsts. Within the four primary alternatives it was strictly first on 25,314 (63.75%). It beat displacement head-to-head on 35,567 triples. The [pairwise file](../evidence/recovery/assessment/paired_triples.csv) reports the opposite sign, comparator minus full. Its `worse` column counts full wins.

These are overlapping combinations of screened practice instruments. They measure sensitivity to which three are chosen. They are neither independent replications nor odds against unseen teams. As a post hoc check, replacing any one instrument while keeping all other scores fixed can affect at most 1,891 combinations. Even losing every affected strict first leaves at least 20,995, a majority of these combinations. No conclusion about selection of hidden instruments follows.

[Four- and eight-method rankings](../evidence/recovery/assessment/triples.csv) · [Jury map analysis](../evidence/identifiability/README.md). The jury separately considers the identification map.

## Measurement and recovery boundary

The 63 public practice instruments were screened for known prior use. Coverage of off-workspace history cannot be assured. The full candidate ran against the local public metering service. Controls replayed the same observations and shared base computation. The [cost record](../evidence/recovery/assessment/costs.json) lists 6,426 images, 3,213 acquisition units and 0.83538 s of integrated exposure in total. It records 63 metered pairs and 63 verified service exits. This was one acquisition set per instrument, without eight separate imaging charges. Detector exposure excludes computation and service overhead.

After the controller was interrupted, the recovery used all original closed lane records to reconstruct the global forecast seal before authorized grading. The original supervisor's CPU time was unavailable and a conservative allowance was charged. The seal was rebuilt without acquiring replacement observations. The [aggregate manifest](data/assessment.sha256) anchors this report. Aggregate consistency checks cannot independently witness the original acquisition, prove every label pairing, or certify external acceptance.
