# Per-pair trust decisions · exploratory

16 December 2026 · Same Sites 3d49281 · Private · Not part of the archived record

After enhancement a raw column can disappear. This tool decides, for each raw nearest-neighbour spacing and without any reference, whether to trust the enhanced value, fall back and re-acquire, or reject the pair. The [protocol](PROTOCOL.md) was written and [hashed](protocol.lock.json) before any reference was opened.

**Result: the ranking did not beat every simple check, so no superiority is claimed.** On 404 held-out simulated parents it found 30.53 real spacings per 100 calls. Starter confidence found 26.90. The rule asked for a 3-point lead over all four baselines with the interval above zero. It held against confidence and neighbour disagreement and failed against count difference and the cutoff margin.

## Held-out simulated parents

404 parents, 136,505 candidate spacings, 23,660 real. Budget: the top half of each parent's candidates.

| Ranking | Real per 100 calls | Method minus | Rule met |
|---|---:|---:|---|
| Method, four signals | 30.53 | | |
| Starter confidence | 26.90 | +3.63 [+3.11, +4.19] | yes |
| Count difference | 28.06 | +2.48 [+2.23, +2.72] | no |
| Neighbour disagreement | 24.89 | +5.64 [+5.20, +6.08] | yes |
| Cutoff margin, registered sign | 6.81 | +23.72 [+23.02, +24.44] | see below |
| Cutoff margin, sign chosen on the fitting half | 29.12 | +1.42 [+0.98, +1.86] | no |
| Shuffle | 18.13 | +12.41 [+11.97, +12.84] | |

The cutoff margin is the best single signal. The method leads it by 1.4 points, which is real and small.

## Two defects in my own protocol, found after scoring

1. **Sign rule.** I fixed each baseline's sign from the difference of class means. For the margin that gave the wrong sign and a score below chance. [posthoc.py](posthoc.py) picks the sign by the registered metric on the fitting half. The margin then scores 29.12.
2. **Unbounded margin.** One dev parent has images whose 1st and 99th percentiles coincide. The finder's scaled map reaches about 10¹² there, in 39 of 32,177 dev candidates. That wrecked the scaling of the margin in the registered fit. [repair.py](repair.py) clips the margin to the normal range and refits. The repaired method scores 31.13 and leads the margin by 2.01 [+1.64, +2.41]. The rule still fails.

Both checks are post hoc. The registered numbers stand as the result. The shipped tool, [tool118.py](tool118.py), uses the clipped margin and the refit, because the registered model's margin feature is unusable. [POSTHOC.md](POSTHOC.md) lists every change made after scoring.

## Transfer, reported separately

| Cohort | Parents | Real candidates | Method | Confidence | Count diff. | Neighbour | Margin, fair sign |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wei, experimental | 64 | 1,614 | 15.46 | 14.05 | 10.39 | 15.38 | 14.94 |
| Sm-BFO | 5 | 968 | 63.02 | 52.80 | 54.01 | **66.29** | 53.77 |
| Ten experimental frames | 10 | 32 | 66.67 | 66.67 | 55.00 | 71.67 | 64.17 |
| Blur, one scene | 1 | 5 | 1.51 | 1.51 | 1.51 | 1.20 | |

On Wei the method is within noise of confidence and neighbour disagreement. On Sm-BFO neighbour disagreement beats the method by 3.27 [1.02, 5.96]. The ten frames and the blur scene are underpowered.

## What the shipped rule does

The tool does not rank. It applies one threshold to each changed spacing: flag for re-acquisition, or reject. [shipped.py](shipped.py) scores that rule against flagging every changed spacing.

| Cohort | Changed | Real | Flagged | Real among flagged | Rejected | Real among rejected |
|---|---:|---:|---:|---:|---:|---:|
| Held-out simulated | 136,505 | 23,660 | 71,322 | 22,144 (31.0%) | 65,183 | 1,516 (6.4% of real) |
| Wei | 93,096 | 1,614 | 16,684 | 1,533 (9.2%) | 76,412 | 81 (5.0% of real) |
| Ten experimental frames | 53 | 32 | 53 | 32 (60.4%) | 0 | 0 |
| Sm-BFO | 1,821 | 968 | 1,821 | 968 (53.2%) | 0 | 0 |
| Blur, one scene | 665 | 5 | 227 | 5 | 438 | 0 |

On the noisy simulated and Wei images it throws out about half to four fifths of the changed spacings and keeps about 95% of the real ones. Flagging everything would be 17.3% and 1.7% real there. Single signals flagging the same number do nearly as well or better: on the simulated set the cutoff margin keeps 21,287 real spacings against the tool's 22,144, and on Wei the count difference keeps 1,563 against the tool's 1,533. **On the ten experimental frames and on Sm-BFO it rejects nothing, so it is the same as flagging every dropped endpoint.** On clean frames the tool adds no selection.

## Coverage

Measurable reference spacings with the starter finder:

| Cohort | Reference | Raw only | Enhanced only | Enhanced plus recovered, half budget |
|---|---:|---:|---:|---:|
| Held-out simulated | 212,064 | 182,518 | 185,249 | 190,241 |
| Wei | 27,804 | 12,378 | 17,947 | 18,118 |
| Ten experimental frames | 514 | 482 | 455 | 464 |
| Sm-BFO | 11,175 | 5,974 | 5,018 | 5,501 |

On the ten frames and on Sm-BFO the raw image alone measures more spacings than the enhanced image with recoveries. Enhancement buys accuracy there, 0.222 against 0.374 px on the 450 shared pairs, and costs coverage. Fallback spacings have a median error of 0.47 px on the ten frames, 0.77 px on held-out simulations and 0.83 px (14.1 pm) on Wei, so a fallback value is a flag to re-acquire.

## Limits

- Exploratory. Earlier studies in this repo had already scored every cohort.
- Starter finder only. The U-Net loses no spacing on the ten frames, and its weights are not in the repo.
- The held-out parents come from the same generator as the fitting parents.
- Labels are fitted or simulated positions. They do not establish true positions.

## Bias bound

`tool118.bias_bound` turns an apparent Ti–O column shift into a range of true Ti shifts using the [thermal study](../physics-118/README.md). It answers only for 3.1, 6.2 and 18.7 nm, and only when the user states whether oxygen stays or moves with the cation. It refuses outside the simulated regime, for another locator or pixel size, when oxygen behaviour is unknown, when any plane in the stated thickness range failed a gate, and below the thermal null spread of 1.9 to 3.0 pm. The bound applies to a shift the user read with the archived fit. The tool reports it once per declared shift and never relabels a spacing. The floor is frozen-phonon sampling scatter, not experimental noise. It is a model bound. It is not a measured correction.

Consistency check, [boundcheck.py](boundcheck.py): per seed block at the three valid thicknesses, the bound contains the imposed 10 pm in 12 of 12 readings for a Ti shift along y, 12 of 12 in the 5×5 box, 12 of 12 at 16 configurations and 10 of 12 with the Abramov amplitudes. For whole-column shifts it is 10 of 12 in the 5×5 box and 11 of 12 with Abramov. These readings share seeds or scenes with the calibration, so this is not independent validation.

## Run

```
python -E -B signals.py      # images only, opens no reference
python -E -B evaluate.py     # opens references, writes results.json and model.json
python -E -B verify.py       # hashes, signals and results reproduced offline
python -E -B shipped.py      # the shipped fixed-threshold rule
python -E -B boundcheck.py   # bias bound on readings the calibration did not use
python -E -B app.py --selftest
streamlit run app.py
<app python> -E -B test_app.py
```

NumPy and SciPy only, on CPU. The app also needs Streamlit and Matplotlib ([requirements](requirements-app.txt)).
