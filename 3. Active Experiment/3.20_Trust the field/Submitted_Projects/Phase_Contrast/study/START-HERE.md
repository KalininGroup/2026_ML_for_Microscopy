# When should a holographer collect another pair?

[Challenge 3.20](CHALLENGE.md) · [Research summary](../README.md) · [Two-page paper](../docs/Holography-paper.pdf) · [Supplement](../docs/Holography-supplement.pdf)

Open [Replay.ipynb](Replay.ipynb) at **sections 2–4**. The software can report one right-minus-left contrast after 4, 8 or 16 pairs. A pair costs one specimen frame and one vacuum reference frame. Even a refusal consumes every frame already acquired.

- **Section 2** follows two examples that start identically. Declining after four pairs saves frames on one and misses a later recovery on the other.
- **Section 3** shows a setting where fixed collection wins. At the generator default Compact declined all 600 simulated attempts. Pooling 16 pairs per attempt reported all 600 within 30 mrad at the same frame cost.
- **Section 4** compares forecasts over 19,200 attempts. Compact used 13.46% fewer frames than quadratic and issued 14 fewer readings. At the same 8,002 reporting stops, combining aligned, weighted waves before phase extraction gave two wrong readings versus 523 for the mean of phase maps.
- **Section 5** shows the initial map and uncertainty overlay. Even the best-looking tiles remain withheld.
- **Section 6** checks the measured Fourier origin. An apparent sign reversal can survive repeated processing with an inconsistent reference convention.

## Check the numbers without installing packages

From the **repository root**, use CPython 3.12 with its standard library.

```sh
python3.12 -IBS check_acquisition.py
python3.12 -IBS study/science/forecast/check.py
python3.12 -IBS study/check_package.py
python3.12 -IBS study/science/reference/check_reference.py
```

The first check should show 398,944 frames, 8,002 issued readings and 11,198 declines for Compact. The [second](science/FORECASTS.md) checks model cutoffs, binomial bounds and selection using archived aggregates. Expect the scheduled Compact threshold of 64. The third verifies the study inventory and saved notebook. The fourth checks arithmetic on one recorded magnetite session. At 64 bins, restored minus shared contrast is −0.887 mrad. Physical polarity remains unknown.

## Choose the next step

| Goal | Open |
|---|---|
| Run the five teaching cases or execute the notebook locally | [Environment and commands](README.md) |
| Inspect a simulation or a pair of recorded intensity stacks | [Input formats and refusal conditions](INPUTS.md) |
| Explore whole maps and the exact generator settings | [Offline viewer](RESULTS.html) and [reading guide](RELEASE.md) |
| Trace the comparisons, interruptions and limitations | [Evidence index](science/README.md) and [verification record](VERIFICATION.md) |
| Check contributor roles, data and software credits | [Research contributions](../CONTRIBUTIONS.md) and [attribution](ATTRIBUTION.md) |

The examples use deterministic arrays. The scientific comparisons use saved aggregates. A local replay cannot establish a dose saving, validate an experimental phase or authorize a spatial display.
