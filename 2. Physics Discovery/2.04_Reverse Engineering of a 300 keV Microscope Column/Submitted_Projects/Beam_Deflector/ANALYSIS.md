# What can a spot tell us about where the beam bends?

When saving a lens sweep, keep the **spread of each spot alongside its center**. In the Level 3 simulation, that extra measurement from the same pixels helped locate the gun deflector along the beam. The median absolute error fell from 254 to 181 µm. Could a calibration engineer then sign off on a ±200 µm position tolerance? The fitted uncertainty rules that out.

[Trace one spot](#trace-one-spot-through-a-failed-correction) · [Compare eight fits](#which-change-earned-its-place) · [Check a tolerance](#how-narrow-can-a-position-interval-get) · [Plan a lab test](#what-would-change-the-lab-decision)

## Trace one spot through a failed correction

An aperture can clip one side of a beam. The transmitted spot can narrow and its center can move even if the deflector stays put. The calibration uses the root-mean-square radius $R$ about the spot's center as a clue to that shift. The displacement $r$ measures how far the center lies from the detector origin.

Why can a small shift matter? In [free drift](proof/README.md), a ray bent at position $z$ with slope $m$ lands at $x=m(D-z)$ on a detector at $D$. Changing the slope can exactly compensate for moving the bend. That ambiguity holds for a single ray. In the microscope, four lens settings change how the beam travels. Distinguishing position from magnetic gain depends on how accurately we interpret differences between views.

**Worked example.** The [manufactured input](study/examples/measurement-template.json#L2949-L2977) pairs ideal optical centroids with a [fixed radius of 0.500 mm](study/offline/fixture.py#L53-L60) for all four deflected spots. This is a constructed failure outside the 63-instrument comparison.

![Manufactured optical input. All four views pass screening, but the revised position interval misses the true position by 0.998 mm.](docs/decision.png)

1. In the third of the four deflected views, the center is $(14.2221,-4.0701)$ mm. Its distance from the origin is $r=14.7930$ mm. The JSON field `r` stores the **radius** $R$.
2. Insert the two readings in the [third fitted regression](study/model.json#L179-L200). It predicts the signed difference between modeled and observed centers along the measured direction of deflection. In millimeters,

   $$
   b_3=-0.027393+0.300956(14.7930/20)-0.308989(0.500)\approx+0.04071.
   $$

3. The [inverse](study/candidate.py#L62-L94) subtracts $b_3$ from the difference in displacements. This view's [residual scale](study/candidate.py#L17-L20) is $0.5\times0.055=0.0275$ mm. Matching the observed center exactly now gives a scaled residual of $-0.04071/0.0275\approx-1.48$. Zero residual would require a prediction **41 µm farther out on the detector**.

The solver fits position and gain across the accepted views, then estimates rotation from the spot directions. In the [saved run](study/tests/detached.txt), all four views passed screening. The original fit recovered the constructed 337.700 mm position. The update returned 339.530406 mm with a reported standard deviation (SD) of 0.416258 mm. Its two-SD interval of **338.698–340.363 mm** misses the reference by nearly a millimeter at the nearer end.

The 41 µm shift concerns one detector residual. The 1.830 mm axial error comes from the combined fit. There is no fixed conversion between the two. [Run the example](START-HERE.md#run-the-optical-example) to see where the correction fails.

## Which change earned its place?

We [trained four ridge regressions](study/learning/README.md) on 32 simulated instruments with known gun settings, one regression per view. The [paired evaluation](study/evidence/recovery/METHODS.md) used 63 other public practice instruments. The solver acquired 102 images once per instrument for [51 units](study/evidence/recovery/assessment/costs.json). The controls replayed those measurements. All shared the source calibration. The last four images supplied the deflected spots for refining three of the 52 properties.

![Mean absolute axial error for eight fits on identical simulated data. The strongest physical refit gave 1.071 mm, a fixed offset 0.700 mm, displacement regression 0.582 mm and the full fit 0.448 mm.](study/science/figures/paired63.png)

**The residual scale matters.** Increasing it gives the prior more influence. With no learned offset, changing the scale from 0.5 to 4 reduced mean absolute error from 1.840 to 1.071 mm. Even a constant offset learned separately for each view reached 0.700 mm at scale 1. Comparing only with the original solver would give spot width credit for several changes.

**Width and recalibration passed the matched test.** Both regressions used scale 0.5, the same rule for adding current residuals and separately calibrated uncertainties. The full fit reduced mean absolute axial error by **134 µm (23%)**, from 582 to 448 µm. Error fell on 42 instruments, tied on two and rose on 19. The [95% paired bootstrap interval](study/evidence/recovery/assessment/contrasts.csv) of 79–196 µm describes the mean reduction. The study resampled whole instruments 100,000 times with the models frozen. The [aggregate check](START-HERE.md#check-the-saved-comparison) recovers the mean difference. The individual records needed to repeat the bootstrap are unavailable here.

**Adding gun-current residuals showed no clear advantage.** [Consistency checks](study/science/METHODS.md#where-current-enters) admitted this term on 48 full fits and 46 displacement fits. Keeping both features and disabling that term increased mean error by 4 µm, with a paired interval from −15 to +21 µm. All methods still used current upstream.

**A better detector prediction can still lose.** In separate [cross-validation on the 32 training instruments](follow-up/cross-fit.csv), a joint Gaussian process reduced mean radial error from 25.2 to 21.7 µm versus the two-feature regression. Mean axial error rose from 291 to 297 µm and its 95th percentile rose from 578 to 676 µm. This is why we compare methods against known geometry.

## How narrow can a position interval get?

**The full correction's two-SD half-width cannot fall below about 584 µm.** This limit comes from the reporting formula and applies when the update succeeds. Other calibrations could have different limits.

Let $p=2$ mm be the [prior SD for position](study/legacy/level324/gfit.py#L10-L11). The [width calculation](study/candidate.py#L99-L102) combines local fit uncertainty $u$ in prior units with an error scale learned on held-out training folds. Using the [saved coefficients](study/model.json#L39-L50) $a\approx1.080662$ and $c\approx0.206382$, the [reported SD](study/guarded.py#L39-L41) $s$ obeys

$$
2s=\sqrt{2}\,p\sqrt{(a u)^2+c^2}
\ \geq\ \sqrt{2}\,p\,c
\ \approx\ 0.584\ \mathrm{mm}.
$$

Even zero local uncertainty leaves the training error term. The median error tells us how close estimates came in hindsight. The interval tells us what precision the model was prepared to claim before seeing the reference.

| Axial position on 63 instruments | Median absolute error | 95th percentile | Mean two-SD half-width | Truth inside ±2 SD |
|---|---:|---:|---:|---:|
| Displacement regression | 254 µm | 2,144 µm | 1,129 µm | 55/63 |
| Both features without extra gun current | 184 µm | 1,631 µm | 1,015 µm | 54/63 |
| Full correction | 181 µm | 1,631 µm | 850 µm | 54/63 |

[Error distributions](study/evidence/recovery/assessment/summary.csv) · [Property rows](study/evidence/recovery/assessment/properties.csv) for `gun_deflector.z_mm`, with `halfwidth_prior` multiplied by 2,000 µm. Three full-fit errors exceeded 2 mm. The largest was 4.499 mm. Two fits reached a parameter bound. The aggregate tables do not show whether those were the same cases.

## How much of the microscope can we trust?

The [52-property score](study/offline/score.py) gives 60% weight to accuracy and 40% to interval quality. It rose by 0.001121 over displacement regression, exceeding the [prespecified 0.0005 threshold](study/evidence/recovery/METHODS.md#scoring-and-uncertainty). Both score and axial error improvements had positive lower bootstrap limits. Position accounted for [84.6% of the score increase](study/science/data/effects63.csv). Mean absolute gain error fell from 0.378 to 0.291 µT per drive unit. Mean absolute rotation error remained 0.172° to the precision shown.

![Of 3,276 individual values, 3,122 were covered. Only 26 of 63 instruments had all 52 values covered. Fifteen false precision claims affected 13 instruments.](study/science/figures/reliability63.png)

The full fit covered 3,122 of 3,276 values, yet only **26 of 63** instruments had all 52 inside their intervals. One missed interval is enough to spoil complete coverage. Properties from the same microscope share measurements.

The [stricter selection rule](study/evidence/recovery/assessment/decision.json) failed on two counts. First, it prohibited new false precision claims. A claim required a two-SD half-width no greater than one tenth of the property's prior SD. An actual error above that tolerance made the claim false. Compared with displacement regression, the full fit [removed four false claims but introduced one](study/evidence/recovery/assessment/adverse.csv). Second, the score advantage over the best of seven alternatives, reselected in each bootstrap draw, remained uncertain (95% interval −0.000027 to +0.000297).

The [identifiability labels](study/evidence/identifiability/README.md) call a property well identified when **one** reported SD is below one tenth of its prior SD. For position, the formula above gives $s/p\ge c/\sqrt{2}\approx0.146$, so this update can never award that label. All 63 rotations received it, yet three missed the audit's 0.5° tolerance. The nominal reference used 87 settings and omitted normalized current. Disagreements between the two designs cannot establish better identification.

## What would change the lab decision?

- **For model calibration**, retain the original settings, approach history, current precision and both spot measurements. The [offline inverse](study/INPUTS.md#ordered-simulation-summaries) accepts compatible simulated summaries only. Withhold physical interpretation when either fit lacks a view. Check for [bounds and fallbacks](study/science/METHODS.md#operational-boundary).
- **For an alignment decision**, check the actual detector return independently. The [position comparison](study/positions.py) accepts [saved centroid triples](study/INPUTS.md#paired-detector-positions) on one calibrated grid, including experimental records. It measures return distance. The axial study establishes no steering benefit.
- **For a first transfer test**, use one column with an independently measured effective deflector position and documented reference uncertainty. Blind the analyst to that position. After validating a separate hardware data adapter, repeat the same lens sweep in different sessions. Compare the frozen regressions on each recording. Report paired absolute errors, signed bias, interval misses and failed attempts. If width fails to reduce error or increases missed intervals, pause before expanding the test. Repeats measure stability on one column. Transfer requires independently referenced columns.
