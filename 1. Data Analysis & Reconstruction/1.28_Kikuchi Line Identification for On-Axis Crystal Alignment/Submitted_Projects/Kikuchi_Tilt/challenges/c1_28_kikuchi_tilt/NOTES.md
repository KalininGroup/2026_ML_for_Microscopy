# 1.28 From a Kikuchi pattern to the tilt: details

The answer and its limits are in [README.md](README.md). Here are the checks behind it, for a reader who wants to find a mistake.

## The rough first move on refused patterns
In the 19 refused patterns of the first three simulated sets the direction was good (4° off in the median, 22° at worst); only the distance was too long. So we wrote a rule, keep the rough move if it leaves less than 2° in at least 90 % of refused patterns, and then made the 48 new patterns (seeds 4 and 5). Numbers: `results/far_log.txt`.

The refused answers depend a little on the computer, because the search has several nearly equal best points. On a second computer they move by up to 1.1° (simulated) and 0.6° (recorded), and 2 of the 20 refused patterns are accepted, rightly (0.08° and 0.13° off). Both results:

| The 20 refused of the 48 new patterns | First computer | Second computer |
|---|---|---|
| Direction off, worst | 5° | 11° |
| Tilt left, worst | 0.87° | 0.91° |
| Accepted there | 0 | 2 |

The light rule, the simplest way to say "which way", is off by 29° (median) and 145° (worst) on the same 20.

**The four refused recorded frames without aperture.** Nobody recorded the true position, so the reference is our own eye: the bright point where the bands meet, to about 0.3°. A second look at the pictures without our marks, by someone who knew the first reading, confirms the points within 0.2°. For the first two frames the registration described below gives them too, within 0.1°; for the last two it does not work.

| Frame (α, β) | By eye, degrees right and down | Our direction off by | Left of the tilt | Light rule, direction off by |
|---|---|---|---|---|
| 21.03.15 (3.12°, 0.24°) | 0.9, -4.6 | 0° | 0.0° of 4.7° | 27° |
| 21.18.00 (-0.80°, -0.89°) | 2.6, 2.2 | 5° | 1.0° of 3.4° | 8° |
| 21.19.13 (-0.80°, -1.07°) | 1.0, 3.5 | 9° | 0.5° of 3.6° | 5° |
| 21.19.56 (-0.80°, -1.08°) | 0.3, 3.6 | 5° | 0.8° of 3.6° | 41° |

**Cases it was not made for**
- **Tilts of 6° to 10°**, beyond the search, which ends 6° from the beam. Set 6, 24 patterns made like the others: 4 answered (tilts below 6.7°, error 0.17° at worst), 2 rough moves (4° and 10° off), 18 without answer. Eight more at 7° to 10°, with fewer random runs in the simulation (seed 61): 7 without answer, and one rough move 142° off, so away from the axis. It came from 4 weak bands (support 15), but the recorded frame 21.19.13 has the same support and its direction is good: a stricter limit would lose it, and we did not add one.
- **GaAs along [001]** (seeds 62 and 63, 8 patterns at 3° to 6°, 8 at 0° to 3°; also with fewer random runs): none accepted, 15 rough moves, 1 without answer. The moves point to the [001] axis, within 4°, and leave at most 0.7°.
- **Not tried:** another crystal, a two-phase or strained foil, a pattern with two poles in view.

## The scale: 21.5 or about 23 pixels per degree
- Per recorded degree of α the pole moves 1.07° (± 0.03, 8 patterns, `results/tilt_log.txt`) or 1.09° (the registration, 9 patterns). Either our 21.5 pixels per degree is too small, and about 23 would fit the stage, or the recorded angles are.
- For 21.5: the beam disc has a radius of 30.1 pixels and the metadata give a convergence angle of 24.46 mrad. This holds if the camera frames used the same beam.
- The band widths also give 21.5, but this ruler reads low: on simulated patterns made at 21.5 it gives 20.0, and its optimum is flat (`results/crystal_log.txt`). With the same error the recorded bands would mean about 23, the value of the stage.
- A part of the mismatch is ours: our answers are about 2.5 % too long also on simulated patterns. Without that the 1.07 becomes 1.04 (± 0.03), and the camera scale itself would be between 22 and 23. To bring our recorded tilts in line with the stage, 23 (a factor of 0.93) corrects both parts together.
- A microscopist of the team would suspect the camera length or the stored convergence angle first, and takes the stage as the better ruler. An opinion, not a measurement. We conclude that our recorded tilts are probably 7 to 9 % too large. With 23 the recorded errors become 0.10° (median) and 0.25° (worst) along α, 0.30° and 1.98° along β (`results/corrected_scale_log.txt`). The 23 was chosen on the same α series; with the stage calibrated on the other seven patterns only, the α error is 0.13° and 0.28° (`results/tilt_log.txt`).
- For a first move of 4° the difference is about 0.3°. With 8 % in place of 3 % for the scale, 7 of the 8 recorded α corrections lie within twice the stated value, instead of 4.

## The β series
Along α the crystal follows the stage. Along β it does not: between -0.61° and 0.44° the pole moves 2.5° per recorded degree, and above 0.6° it turns back. Two patterns show that the recorded angles alone do not fix the orientation: at (α, β) = (-0.80°, 0.55°) the crystal is almost on axis, at (-0.72°, 0.67°), 16 minutes later, the pole is outside the aperture, about 2° away or more (judged by eye). The stage had moved by 3.5 µm between two images of the session. A bent foil, with the beam on a new spot after each β tilt, would do this. We have not tested it.

The direction of β follows from the geometry of the holder, and its sign from the lower half of the β series.

## More checks
- **Two other methods give the same pole.** The symmetry rule (plain sum) falls within 0.5° on 15 of the 19 accepted recorded frames, and there it usually agrees within 0.01°. Matching each frame to the mean star of the others (`register.py`, the registration) agrees within 0.02° (median) and 0.06° (worst) on the 19, including the β series. So the β problem is not in the reading of the pattern.
- **Other thicknesses, star turned by a random angle**, nothing retuned, 24 new patterns each. At 200 nm all are answered, error 0.06° median and 0.30° worst. At 50 nm the bands are weaker: 17 answered, 0.08° and 0.31°; 7 refused, 3 of them needlessly.
- **Refusing is not one limit.** Simulated patterns above 4°: 4 of 14 answered in the first set, 14 of 20 in the new set of the same thickness with the star turned, 9 of 18 at 50 nm.
- **If the symmetry rule too may refuse** 12 patterns, those where its best point stands out least, 12 (divided) or 17 (plain) of its 48 answers are still wrong.
- **Symmetry rule on the recorded α series:** the plain sum has 0.18° median and 1.99° worst, the divided one 3.41° and 4.78°. So the version with fewer errors in the simulation fails on the recorded frames.
- **Published work agrees on the approach and the range.** [Cattaneo et al. 2024](https://arxiv.org/abs/2406.14151) cross the bands of one pattern and state a limit of 5° of tilt. They report about 0.006° in simulation, ten times better than we do, on smaller tilts (up to 2.3° against 4.5°). We did not repeat their method. Our answers overshoot by about 2.5 % of the tilt, which explains most of our 0.06°.
- **Repeats.** Frames repeated at the same angles differ by 0.01° and 0.02°; another computer moves the accepted answers by up to 0.07°.
- **β while only α was moved** (8 frames): our β correction stays the same within 0.04° (median; 0.12° worst).
- **Aperture inserted** (8 frames). The method drops everything within 44 pixels of the beam, and the aperture leaves light only to about 50: it cannot see these patterns. In the last two (21.29.14, 21.29.37) the star inside the disc looks centred on the beam to the eye.

## Optional closed loop, in simulation
Read the pattern, tilt, look again (`loop.py`). The simulated stage turns 9 % too far along one axis, the mismatch we had measured along α. It reaches the axis in 23 of 24 cases, in one move (5) or two (18), ending 0.02° away (median; 0.09° worst). The other case was refused at the start: the loop was not repeated with the rough first move.

## Commands for the checks
```bash
python simulate.py 4 24 2 50 && python check.py 4 sim 2         # 50 nm thick, star turned; the same with "3 200" for 200 nm
python simulate.py 4 24 4 100 3 6 && python check.py 4 sim 4    # 3 to 6 degrees; the same with "5 50 3 6" for 50 nm
python simulate.py 4 24 6 100 6 10 && python check.py 4 sim 6   # 6 to 10 degrees, beyond the search
python outside.py make 110 8 7 10 61 && python outside.py read 61   # 7 to 10 degrees; [001]: "001 8 3 6 62" and "001 8 0 3 63"
python far.py                # refused patterns: is the rough move good?
python evaluate.py           # comparison with the registration; 1 minute
python crystal.py            # the scale from the band widths; "python crystal.py sim" tests it on known patterns
python loop.py 32            # closed loop, on a 32-core machine
```
