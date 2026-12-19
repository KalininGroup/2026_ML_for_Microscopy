# 1.28 From a Kikuchi pattern to the tilt

> **In one sentence:** from one Kikuchi pattern of GaAs near [110], which bands do we see, and how far and which way must we tilt to reach the zone axis? On 60 simulated patterns with known tilt we answer 48, with a median error of 0.06° and 0.36° at worst (a simple symmetry rule is wrong by more than 0.5° in 10 to 14 of those 48).
> On the recorded α series we agree with the stage readings within 0.17° (median) and 0.33° (worst). Along β we disagree with the recorded angles by up to 2°, and we think the cause is not in the reading of the pattern.
> Our tilts on recorded patterns are probably 7 to 9 % too large: they differ from the stage by that much. With the scale fitted to the stage (23 pixels per degree, not 21.5) the α error is 0.10° (median) and 0.25° (worst); β stays off by up to 2°.
> When a pattern is too far from the axis for a full answer, we still say which way to tilt. On 48 new simulated patterns at 3° to 6°: 28 full answers, 19 directions right within 11°, 1 without answer. Beyond 6° it is mostly silent, but in 1 of 32 patterns it pointed the wrong way.

| | |
|---|---|
| Status | Done on the recorded frames up to 3.4° of tilt: bands, pole, α and β corrections with uncertainty. Further away often only the direction. β not confirmed by the recorded angles. Patterns with the aperture inserted: not solved |
| Data | Real: 31 different camera frames of AlGaAs/GaAs at 300 kV, 23 without aperture ([Zenodo](https://doi.org/10.5281/zenodo.25202751)). Simulated: 60 patterns with known tilt, and 144 more in smaller sets |
| Please check first | The calibrated camera scale of these frames (first doubt below), and whether the beam or α moved during the β series |

## The problem
Atoms appear as columns only when the crystal is aligned with the beam to a fraction of a degree. *Kikuchi bands* are bright stripes fixed to the crystal; they cross at the *pole*, the direction of the zone axis. The step from the pole to the direct beam is the tilt to make.

## What we did
Each pattern is read alone: no training, no reference pattern (`bands.py`).
1. **Remove the beam** and its halo; find its centre.
2. **Search the pole:** the place, up to 6° from the beam, where the strongest straight bright strips cross.
3. **Fit each band** freely. The pole is the point closest to all bands.
4. **Name the bands** by comparing their angles with the planes of the [110] zone of GaAs.
5. **State the uncertainty:** the scatter of the bands around the pole, 1.5 pixels for the beam centre and 3 % for the scale.
6. **Refuse** if fewer than 5 strong bands cross in one point, or if their angles do not fit the [110] star. If at least 4 bands were found we still give a **rough first move**: go that way, then look again. Its distance is not to be trusted.
7. **Turn pixels into tilt** with 21.5 pixels per degree (probably too small, see the first doubt: for recorded patterns multiply the tilt by 0.93). α moves the pole in one direction, read from the α series; β is taken at right angles to it.

## Results

![Bands, known tilts, alpha and beta](result.png)
*Top: an answered pattern; a refused one, where the direction is 5° off and our circle lies 1° beyond the point where the bands meet; what one rough move leaves on new refused patterns. Bottom: simulated patterns, true and found tilt; correction along α against the recorded α (the points should lie on the line); the same for β. The first pattern is better than the typical case (0.05° in α, the median is 0.17°); the second is the refused frame where the rough move leaves most.*

**Simulated, against two simple rules.** The *symmetry rule* looks for the point around which the pattern is unchanged by half a turn, as a plain sum or divided by the overlap. The *light rule* follows the lean of the diffuse light; it was tuned on these same patterns, which favours it. Error = distance between true and found tilt, lower is better:

| 48 patterns that our method accepts | Median | 90 % of the cases below | Worst | Wrong by over 0.5° |
|---|---|---|---|---|
| Light rule | 1.67° | 3.19° | 3.49° | 43 |
| Symmetry rule, plain sum | 0.08° | 3.67° | 5.85° | 14 |
| Symmetry rule, divided by the overlap | 0.08° | 5.76° | 8.73° | 10 |
| **Bands (ours)** | **0.06°** | **0.19°** | **0.36°** | **0** |

The other 12 we refuse: there our answer was wrong every time, by 0.8° (median). Of the 46 patterns below 4° we answer 44.

**Refused: which way?** Our rule, keep the rough move if it leaves less than 2° in at least 90 % of the refused patterns, was fixed before these patterns were made (`far.py`):

| 48 new patterns, 3° to 6° of tilt | |
|---|---|
| Full answer | 28, error 0.16° at worst |
| Refused, rough move given | 19: direction off by 1° (median), 5° (worst), 11° (worst on a second computer) |
| Tilt left after that one move | 0.56° (median), 0.87° (worst), 0.91° (second computer): the next pattern can be read |
| Refused, no answer | 1 |

**Outside these conditions** (tested afterwards, [details](NOTES.md)):
- **Tilt of 6° to 10°**, beyond our search, 32 simulated patterns: 4 right answers, 2 good directions, 25 without answer, and **one rough move 142° off, away from the axis**. Nothing warns of it: if the next pattern is not closer, go back.
- **Another zone, [001]**, 16 simulated patterns: never accepted as [110], but 15 get a rough move, towards the [001] axis. So a rough move leads to the axis in view, which may not be the one wanted.

**On the four refused recorded frames without aperture** the direction agrees within 9° with the point where the bands meet, and at most 1.0° would be left of 3.4° to 4.7°. The reference here is our own eye, good to about 0.3°, not a measurement.

**Recorded, α series** (-4.15° to 1.97°, 8 patterns; a ninth refused). Nobody recorded where the zone axis is, so the error is the disagreement with the other seven patterns: **0.17° median, 0.33° worst**. Always answering the middle of the series gives 1.47° and 3.17°, the better symmetry rule 0.18° and 1.99°.

**The same recorded patterns with the corrected scale** (`corrected_scale.py`):

| | 21.5 pixels per degree (ours, used on this page) | 23 pixels per degree (fits the stage) |
|---|---|---|
| α error, median / worst | 0.17° / 0.33° | 0.10° / 0.25° |
| β disagreement, median / worst | 0.34° / 2.06° | 0.30° / 1.98° |

The 23 comes from this same α series, so the smaller α error is no independent proof. When each pattern is judged with a stage calibration fitted on the other seven only, the error is 0.13° / 0.28° (`tilt.py`): a small gain. β hardly changes: the scale does not explain it.

**Recorded, β series** (14 patterns, 11 answered): disagreement in β 0.34° median, **2.06° worst**. The pole first moves 2.5° per recorded degree, then turns back. A bent foil, with the beam on a new spot after each β tilt, would do this; we have not tested it.

**With the aperture inserted** (8 patterns): all refused, with no direction. The method cannot see inside it.

**Bands.** In all 19 accepted frames we find 2-20, 004, the two 1-11 and the two 1-13.

**Optional closed loop, in simulation:** 23 of 24 cases reach the axis, in one or two moves, 0.02° away (median; 0.09° worst). The other was refused at the start.

## Why we believe it
- **The simulation shares almost nothing with the method.** It is a frozen-phonon multislice calculation (`simulate.py`; the thermal diffuse scattering makes the bands) with the brightness and noise of the camera; the method only looks for straight strips. They share the scale, so it is not tested here. The limits for refusing were fixed before the 60 patterns of the table were made.
- **Another method gives the same pole.** Matching each frame to the mean star of the others (`register.py`) agrees within 0.02° (median) and 0.06° (worst) on the 19 accepted frames, including the β series.
- **Published work uses the same idea** and states a limit of 5° of tilt ([Cattaneo et al. 2024](https://arxiv.org/abs/2406.14151)). Its error in simulation is ten times smaller than ours, on smaller tilts ([details](NOTES.md)).

## Limits and open doubts
- **The camera scale and the stage disagree by 7 to 9 % along α, more than the 3 % we state.** Our reading: 21.5 pixels per degree is probably too small, about 23 fits the stage, and our tilts on recorded patterns are 7 to 9 % too large, about 0.3° on a move of 4°. Not all of this is the camera: about 2.5 % is our own reading, which is too long in simulation too. The factor 0.93 corrects both together. Our 21.5 comes from the beam disc and that convergence angle. The band widths also give 21.5, but on simulated patterns this ruler reads 7 % low, which also points to about 23. The code still uses 21.5.
  ***Question for R. E. Díaz and R. D. Peña, who recorded the data:*** *what is the calibrated camera length, or the number of pixels per mrad, of the FluCam in these frames, and were the α angles read from a calibrated stage?*
- **The stated uncertainty is right for the pattern, too small for the stage.** In simulation 92 % of the true tilts lie within twice the stated value (86 % expected). On the recorded α series only half do (95 % expected): count on about 0.3°, then look again.
- **β has no confirmation.** *To ask the authors:* did the beam or α move during that series?
- **Only [110] GaAs, one foil, one session.** Another zone needs its own list of planes. The main simulation is pure GaAs, 100 nm thick.
- **Mirror names cannot be told apart:** 1-11 and -111 may be exchanged. Band widths are not measured well enough to support the names. An expert should confirm them.

## How to run it
Python with numpy, scipy, opencv, matplotlib, h5py; abtem 1.1 for the simulation only. Download the dataset into `data/1.28/` at the repository root and create `outputs/1.28/`. In this folder (first number = processes):

```bash
python bands.py "../../data/1.28/21.05.08 FluCam -233 +024.emi"   # one pattern; under 1 minute
python check.py 3 real       # all recorded frames; 13 minutes
python tilt.py               # corrections against the recorded angles
python simulate.py 4 60 1 && python check.py 4 sim 1   # 60 known patterns; 15 to 20 minutes with 4 processes
python corrected_scale.py    # the recorded errors with 23 pixels per degree
python baseline.py           # the two simple rules
python figure.py             # the figure; needs the results of sets 1, 4 and 5
```
Other commands: [NOTES.md](NOTES.md). Run again for this page: all except `loop.py`; sets 1 to 3 and the recorded frames from an earlier clean copy. Output in `results/`.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Data: R. E. Díaz and R. D. Peña, Purdue University, [Zenodo](https://doi.org/10.5281/zenodo.25202751), CC BY 4.0.
- Crossing the bands of one pattern: [Cattaneo et al. 2024](https://arxiv.org/abs/2406.14151). We follow the idea; the code is ours.
- The same idea for automatic tilting: [Huang et al. 2023](https://doi.org/10.1093/micmic/ozad067.359), a two-page abstract.
- Simulation: atomic potentials from [abTEM](https://github.com/abTEM/abTEM).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
