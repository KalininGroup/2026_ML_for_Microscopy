# Software and model provenance

[Run the workflow](README.md) · [Supply a simulation or reference](INPUTS.md) · [Methods and evidence](science/README.md)

The entry point is `run.py`. The original challenge [Fourier operations and metrics](holography/starter.py) and [simulator](holography/synthetic.py) retain their upstream bytes. See [source attribution and the pinned revision](ATTRIBUTION.md) and [the full MIT notice](STARTER-LICENSE.txt). No old raw stack or trial-level assessment record is bundled. The numerical modules use NumPy and SciPy. Public TIFF checking additionally uses Pillow.

## Choosing a scalar control

The purpose of the first nine methods is to expose the accuracy cost of compulsory reporting. Each issues once, even on severely degraded simulations. Every other method may refuse. All report opportunities use pair 4, 8 or 16. Each pair adds one object image and one separate empty-reference image.

| Name passed to `--method` | Estimator and decision |
|---|---|
| `arithmetic4`, `arithmetic8`, `arithmetic16` | Reconstruct each pair with the starter, then average phase maps. |
| `pooled4`, `pooled8`, `pooled16` | Sum detector counts in each arm before the single reconstruction. A changing phase can invalidate this shortcut. |
| `weighted4`, `weighted8`, `weighted16` | Apply an arm-specific piston alignment and soft weighting before evaluating phase. |
| `starter` | Use the upstream three-look Student rule, .08 median visibility threshold and .030 rad half-width limit. |
| `matched` | Keep the starter estimator and interval, changing only the half-width acceptance cutoff to the historical 0.02721238473 rad rate-matched value. |
| `wait` | Wait for information 64 or the cap. No early forecast. |
| `compact`, `quadratic` | At an unqualified scheduled look, refuse based on a boosted or quadratic-logistic forecast. |
| `projection`, `generous` | At the same looks use the highest observed power, scaled by 1 or 1.5625. A low-visibility check can defer refusal. |
| `guarded` | Require a Compact refusal and corroboration from the quadratic or generous rule. |
| `rescue`, `rescue_bright` | Suppress certain early refusals if recovery appears possible. The first requires both brightness and stability for this protection. |
| `capacity`, `boost`, `union` | Use the brightness-protected parent at the scheduled looks. Between them, allow additional refusals from the analytical, learned, or combined check. Extra looks cannot authorize a report. |
| `wait48`, `projection48`, `static48`, `pooled48` | Separate prospective controls using a threshold of 48. The static variant removes low-visibility protection. The pooled variant reuses projection stops with a raw-sum reconstruction. |

Run `python -IB run.py methods` for the 26 accepted names. The [direct comparison](evidence/recovery/README.md) has 25, excluding the additional historical `matched` control. Historical data tables can mention ablations, timing studies or other research methods that are not CLI modes. The [independent eight-condition study](science/ACQUISITION.md) fitted the matched cutoff on 9,600 separate scenes. Applying it to another input does not ensure matched reporting rates there.

[Scalar replay](holography/scalar.py) wraps each controller in a paid iterator and checks the stop and spending. A yield hands over exactly one object/reference pair. The timestamped information history is calculated from the consumed prefix only. [Study kernels](holography/stopping/serial.py) retain their numerical behavior. The public dispatcher also records refusal reasons and comparison widths. [Batch grading](holography/score.py) delays reading the independent phase targets until all policies have stopped on all indexed scenes.

The measured power proxy is a shot-floor-adjusted squared sideband amplitude. An arm with proxy h and mean count c receives weight √(h/c), clipped to [.002, .65]. The information proxy for each arm is the square of the sum of weighted √(hc), divided by the sum of squared weights times c. Combine the two arm values harmonically. With stable balanced conditions it scales approximately as the pair count times intensity times squared visibility. The [implementation](holography/stopping/measure.py) retains exact numerical floors and the fixed Fourier taper. This quantity cannot measure a time-independent background bias.

## What is learned?

The [stopping asset inventory](holography/stopping/_pins.py) covers five JSON files. The [scheduled forecast record](science/FORECASTS.md) connects the fitted parameters to each training and calibration split.

- **At pairs 4 and 8**, the [boosted trees](holography/stopping/tree.json) and [quadratic logistic regression](holography/stopping/quadratic.json) use 15 features of the observed prefix. The 10,800-history training pool and 28,800-history refusal calibration are shared by these two alternatives. Neither fit used the separate 9,600-field [starter adjustment](holography/stopping/matched.json).
- **Between scheduled looks**, other policies use the [additional forecast models](holography/stopping/models.json) and [cutoffs](holography/stopping/cuts.json). Their development and calibration cost 806,400 simulated frames across nine conditions. This budget belongs to those additional predictors.

All parameters remain fixed during replay. The [controller](holography/stopping/rules.py) can refuse early. It cannot change a previously accepted reading. In the estimator comparison, the [arithmetic method](holography/stopping/serial.py) extracts a phase map for each pair, then averages maps. The [complex-wave method](holography/stopping/measure.py) aligns each arm, weights by fringe visibility, combines the waves and then extracts the phase. The 523 versus two error count compares these complete procedures. An equal-weight aligned-wave control would be needed to isolate the effect of weighting.

The [motion inventory](holography/motion/_pins.py) covers two additional JSON files.

| Asset | Meaning | SHA-256 |
|---|---|---|
| `coefficients.json` | Frozen 14- and 61-coefficient residual fits plus the subsequent static switch threshold | `94989dfcbfcbc57df0272a8f71f9900c3fc177f16e3b19eb546fb786553cae24` |
| `upper.json` | Upper-error tile ranker for the **ungated** adaptive estimate, exactly one bias and 65 trees | `d77e56b86bb8b668437a7b07201a78981a8e8d81998793d272f1b27558fd4919` |

The original temporal fits used 1,920 simulated parents. The cutoff for the switch came from 640 new static histories. The [full-stack diagnostic](holography/motion/diagnostic.py) uses a physical shift or localized phase adjustment, then two independently fitted response models. The supplemental corrections use temporal differences, remain inside the prior optical aperture and exclude the zero-frequency component. The numerical routine replicates an input internally to preserve the original batch-reduction convention. This has no effect on the number of independent observations.

The most recent tile ranker used 640 additional simulated parents. Its input has 56 observed features per tile. The target was the logarithm of the worst normalized error within the tile, including the horizontal ramp allowance. The tree ensemble estimates its 95th percentile. There are no phase labels or case IDs in the predictor. The source training model archive had SHA-256 `9bdd9f10b8212167a5a4fd2794ab1156781dc494b7443f05f239f3d5ef8bd05f`. After verification of the parent and model manifests, only `upper_bias` and `upper_0` through `upper_64` were read. The exported numerical nodes retain exact floating-point cutoffs and leaf values. A separate mean regressor in that archive was excluded. The export contains no fitted-scene record or serialized Python object.

The [calibration audit](science/REPORTING.md) explains why no tiles could be authorized. A low score can suggest a location to inspect. It is neither a probability nor a validity certificate. The static switch and a favorable full-field estimate also do not supply calibrated uncertainty.

## Reference handling

[Common-origin inspection](holography/reference/check.py) compares arms, detects differing local peaks, checks clipping and repeated frames and compares disjoint chronological halves where possible. An ideal residual phase ramp and the measured split differences are diagnostics. The wrapper suppresses the physical contrast and field map. The [pinned public reader](holography/reference/luo.py) uses a different operation, reassigning spatial reference coordinates while the carrier remains fixed. Its inputs and exclusions are documented in [INPUTS.md](INPUTS.md). No operation here validates an instrument.

## Verification boundary

The [numerical tests](tests/test_replay.py) exercise deterministic fringes, all stopping methods, strict prefix consumption, malformed inputs, motion and gradient agreement, changed-asset handling, and physical refusals. A separate preparation check compared all 25 matched methods across six deterministic inputs with the archived batch implementation. All 150 stop, spending, map, scalar and width comparisons agreed. This is a software consistency check. Results of the larger studies come from their archived aggregate evidence.

The package checks SHA-256 digests before loading its numerical models. These comparisons detect accidental changes. They cannot establish authorship, redistribution rights or transfer to a new instrument. See the [software checks](VERIFICATION.md), [evidence guide](RELEASE.md) and [component-specific licenses](ATTRIBUTION.md).
