# What does the microscope learn?

The optical model predicts where a deflected beam should land. The camera summarizes a finite spot. Their centers can disagree along the direction of deflection. **Four small ridge regressions learn that discrepancy**, one per deflected view. Each has an intercept, a displacement slope and a spot-radius slope. The optical inverse then uses the adjusted residual to estimate the gun deflector's height, gain and rotation.

Simulation supplies training examples with known geometry. At inference the learned correction needs only the measured centroid and RMS spot radius. A physical model still performs the inversion. The training demonstration below isolates this optional regression stage. It never opens a production model, uses a camera or changes the solver.

## Try it

From the Geometry package root, use Python 3.10+ with NumPy. The package was checked with Python 3.12 and NumPy 2.3.5. No other scientific libraries are needed for these commands.

```bash
python3 -IB learning/train_demo.py --demo
python3 -IB learning/train_demo.py --check
```

The first command fits three alternatives per view using 16 **invented** instruments and measures error on four other invented instruments. The second checks analytical coefficients, ridge shrinkage, held-out predictions, split separation and invalid inputs, entirely in memory.

Two artificial validation spots in the first view have identical 12 mm displacement. A distance-only model must give them the same answer.

| RMS spot radius | Constructed radial offset | Distance only | Distance and radius |
|---:|---:|---:|---:|
| 0.8 mm | 24.40 µm | 16.00 µm | 24.39 µm |
| 2.2 mm | 7.60 µm | 16.00 µm | 7.61 µm |

The example deliberately makes radius informative. It tests the arithmetic. The numbers in this table are **not experimental results**. The [63-instrument study](../evidence/recovery/README.md) separately measured the effect on physical parameter recovery. Adding radius reduced simulated height MAE by 0.134 mm relative to displacement regression, with a paired descriptive range of 0.079–0.196 mm. That comparison includes each method's calibrated widths and automatic current decisions. The extra gun-current term itself had no clear advantage. The [training-size sensitivity](sensitivity/README.md) used the earlier development cohort only and could not establish that adding further examples now would help.

## Follow one spot through the fit

**1. Form the training target.** For a development instrument with known gun geometry, keep its independently inferred source state fixed. Predict the optical centroid at that known gun position and gain, then rotate the prediction by the known gun angle. Write the measured and predicted detector centers as two-dimensional vectors m and v in mm. The signed radial mismatch in mm is

    y = (v − m) · m / ‖m‖

The complex-number equivalent is the real part of (v − m) times the conjugate of m divided by its magnitude. This is a projection, so transverse discrepancy does not enter the radial label. Subtracting the two vector lengths can give a different answer. In the teaching CSV the two model columns already contain the rotated v. Only development data may provide those supervised targets.

**2. Fit each view separately.** With RMS radius r in mm, use a row x = [1, ‖m‖/20, r]. The distance control drops r and the constant control uses only 1. Center the two feature columns over the supported training examples for that view without changing the column of ones. With centered matrix X and coefficients b, minimize

    ‖Xb − y‖² + 0.01 (b₁² + b₂²).

Setting the derivative to zero gives (XᵀX + diag(0, .01, .01)) b = Xᵀy. The intercept has no penalty. Subtract the fitted slopes times their feature means from the centered intercept to express the answer in the original coordinates. The objective uses a **sum**, so dividing it by sample count without scaling the penalty changes the result.

In the toy design, the centered displacement and radius columns are orthogonal. Their sums of squares are 0.8 and 7.2. With noiseless targets, the ridge slopes must equal the generating slopes times 0.8/0.81 and 7.2/7.21. The in-memory check verifies those exact values. It also checks recovery of the original generating coefficients with unpenalized least squares. The distance-only model absorbs the omitted radius contribution at the mean training radius into its intercept.

**3. Apply the learned offset inside the optical inverse.** For each accepted view, compute b(x) from the measured features. For a trial height and gain, the production residual is

    (‖predicted center‖ − ‖measured center‖ − b(x)) / view scale.

The full solver uses a 4 × 7 interpolated optical response, a robust soft-L1 least-squares fit with prior penalties and bounds, and a screened optional beam-current likelihood. It infers rotation from the phase of the summed complex cross-products. The pure NumPy teaching example ends at b(x). See [candidate.py](../candidate.py) for the downstream equations and [guarded.py](../guarded.py) for the protected update of three properties.

**4. Estimate uncertainty separately.** During original development the 32 training instruments were sorted into eight whole-instrument folds by zero-based position modulo eight. Each fold used coefficients fitted on the other 28 to predict four held instruments. For each property and policy, let e be those signed estimation errors and u the corresponding local SDs, both in prior units. Store a = RMS(e/u) and c = RMS(e). The final reported SD for a new local estimate u is √[((au)²+c²)/2] in prior units. Rotation uses the same local u of .02 for every successful fit. Its calibrated width consequently cannot rank those instruments by risk. The reported widths are marginal and do not certify the entire column.

## Where the training boundaries are

The production gun regressions used the original 32 public development instruments, with the final coefficients refitted on all 32. A separate, older six-instrument source calibration combines a count-based regression and a kernel discrepancy correction. It remains shared by the comparisons, including the one called no_current. The demonstration neither reproduces that earlier calibration nor fits uncertainties. The 63 later instruments were for paired assessment only. No new coefficients from this demonstration enter the tested build.

The [teaching implementation](train_demo.py) follows the original training function `betas` in `finalize.py` and the tested [feature code](../candidate.py). A source-only parity check used artificial responses and both complete and masked inputs. All intercepts and slopes agreed with the original per-view fitting function within 10⁻¹². No original study observations or fitted arrays were used for this demonstration. [Source fingerprints](source.json) document the reference versions.

For your own labeled development summaries and separate unlabelled queries, see [the CSV guide](INPUTS.md). For the tested 52-property solver, use the [package entry point](../README.md).
