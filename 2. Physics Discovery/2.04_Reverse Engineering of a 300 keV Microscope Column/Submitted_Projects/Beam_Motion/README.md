# Titan column inference

Declared levels are L1, L2 and L3. Launch the assigned level once, in a fresh CPython 3.12 process from the archive root.

```sh
python solve.py --level "$LEVEL" --seed "$SEED" --url "$URL" --out "$OUT" --team "$TEAM"
```

Use the assigned numeric IPv4 loopback URL with its explicit port. OUT must be a fresh filename in an existing writable directory. One JSON document is written there. The directory must allow atomic replacement and hard links for L3. Allow normal assertions and a writable temporary directory and JIT cache. Leave EDMORE_EMTWIN unset and exclude loopback from proxying.

Use the organizers' installed MLM3_Challenges and EDMORE with their public client, optics and full public model layout, including vendor/talos-twin/nexus/titan_3217_tem.yaml and the sibling vendor/emtwin. All levels use the same interpreter and installed dependencies. No setup, service discovery or download at runtime. No browser, AutoScript or GPU is required. The only instrument connection is the assigned HTTP client.

## Methods

- L1 uses the team’s Dozen rep10 method developed before kickoff. It requires ten usable frames at each of twelve poses (120 images at binning 4, 60 full acquisitions). The launcher verifies the L1 file before dispatch. This variant propagates uncertainty by pose through the same six ordered block fits. It contains no L1 practice-derived uncertainty multipliers.
- L2 uses Oscar V3 and Claude's X3I arm E adapted to the installed client. It projects the 52-dimensional fit to the 33 declared coordinates. The guarded condenser refinement, aggregate calibration from 16 development columns, conditional second pass and three metrology stages depend on time and support. The optimizer uses the installed emtwin numerical routines including _dp_segment and _paraxial_map. The metrology code imports static public design constants. The calibration table retains only the two consumed maps. Intermediate measurements from this invocation are held in a temporary working directory.
- L3 uses the V3K image fit, guarded J5G current refinement and conditional C3 second pass. It uses the installed public trace_kernel and RaySim.transfer with the team's reduced optics model, aggregate calibration and the public hysteresis scale. The replica and later metrology chain are excluded. Diagnostic stages on stdout distinguish provisional estimates from a full fit.

L2 and L3 checkpoint the same output during execution. A prior or incomplete fit can remain after interruption. Check the return status and the last stage before interpreting the estimates. L1 refuses incomplete pose support and may leave no file. The identifiability labels are inferred from reported standard deviations relative to the respective prior widths.

Reference interfaces were reviewed against [MLM3_Challenges](https://github.com/christophys/MLM3_Challenges/tree/22869598d4662abd09d95ef509d1f6e68bbcf054) and [EDMORE](https://github.com/ben-mengz/EDMORE/tree/aaf8d5f9cf0cb6f18fd68546ea89dbd1fcdcf0ae). The methods require compatible installed providers on evaluation day. Team code was adapted and integrated with Codex. No upstream package, previous answers or saved camera frames are included.

## L1 uncertainty

The original team estimator fits six ordered blocks in public prior units. Position, half-width and gain are fitted for each lens. Position, gain and rotation are fitted for each deflector. Point values stay fixed during uncertainty propagation. The additional calculations use the local public nominal model and require no further images.

The code linearizes the camera observables around each block's fitted state. It propagates prior shrinkage, earlier fitted parameters, still-nominal parameters and uncertainty of each measured pose. It allows the model errors of all ten repeats of a setting to be correlated. Conditional on the geometry, errors from distinct poses are treated as uncorrelated for this term. Large residuals can only increase the inherited camera-space error budget. Independent finite-count scatter is added using sample covariances with a count-based floor. A separate bias allowance covers finite bin phase for a uniform circular footprint and a remaining local iteration step.

This is a first-order conditional RMS estimate. A systematic error aligned with the same optical modes, a distorted footprint or correlation between settings can invalidate the uncertainty model. A weak block, a subpixel predicted disk or contact with the fit box keeps at least the original local width. A numerical or timing fallback retains the earlier conservative widths for the whole run and prints a diagnostic. These widths use the last local regularized normal matrix with lower bounds in prior units. For a lens the bounds are 0.10, 0.025 and 0.025 in the order above. For a deflector they are 0.10, 0.015 and 0.015.

A ratio of standard deviation to prior width below 0.10 yields `well`, from 0.10 to below 0.50 yields `coarse`, and 0.50 or above yields `not`. No empirical coverage guarantee is implied. The change applies only to L1.
