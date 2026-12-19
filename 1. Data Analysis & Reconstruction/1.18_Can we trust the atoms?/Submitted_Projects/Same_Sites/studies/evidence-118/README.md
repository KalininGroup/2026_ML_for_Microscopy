# What to trust after smoothing: failure example, trade-off, simulation control, warnings

16 December 2026 · Same Sites 47336ee · Private · An addition to the archived record

The challenge lead asked for four things: one clear failure example, the measurement trade-off per image, a simulation control plot, and a plain account of whether the warnings work without reference labels. This folder holds them. The [protocol](PROTOCOL.md) fixed the frame, the crop, the plot and the expected control result, and was [hashed](protocol.lock.json) before the new renders and before any per-frame count was read.

The original starter comparison is kept as the starter ships it. The alternative order of operations is reported beside it and never replaces it.

## 1 · A failure example

![Frame 4, the same crop raw, through the starter's smoothing pipeline, and filtered first](fig1-failure.png)

The frame is the one with the most returned spacings, frame 4, and the crop is the 96 px window holding the most of them. Both were chosen by the written rule.

The starter scales the raw image to its 1st and 99th percentiles, filters the scaled image and keeps peaks above 0.25. Filtering lowers the peaks while the cutoff stays where it was. In this frame the starter's pipeline loses six columns that the raw image found, most of them weak columns at the particle edge that fall just under the cutoff, and seven raw-measurable spacings go with them. Filtering first and scaling afterwards puts five of the six back above 0.25. Six of the seven spacings return.

The right panel shows why. Every column lies on one line: the two orders produce the same peaks on two different scales, so the only thing that changes is where 0.25 falls. One column in the frame sits just above both cutoffs and is still missed: a brighter pixel inside the finder's 9 × 9 window takes its place as the local maximum.

**The two orders differ only in the cutoff.** In all 10 experimental frames and all 4,848 held-out synthetic images, every detection from the starter's pipeline appears at identical coordinates when filtering first. Filtering first only adds detections: 15 on the ten frames and 5,901 on the synthetic images ([nesting.json](nesting.json)). On the Wei images one order's detections always contain the other's, but the direction flips: the starter's pipeline holds every filtered-first detection in 92 of 94 images, and the reverse is true in 50.

## 2 · The measurement trade-off

![Per-image coverage, agreement, precision and extra detections for three arms](fig2-tradeoff.png)

Pooled over the ten experimental frames, 514 reference spacings:

| Arm | Spacings measurable | Agreement with fitted references (px) | Precision | Recall | Missing | Extra |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 482, 93.8% | 0.374 | 0.924 | 0.964 | 25 | 56 |
| Starter's smoothing pipeline | 455, 88.5% | 0.222 | 0.927 | 0.927 | 51 | 51 |
| Filtered first | 474, 92.2% | 0.222 | 0.929 | 0.949 | 36 | 51 |

Agreement is the mean absolute spacing difference on the 450 spacings measurable in all three arms. That is the same set as the archived raw-against-starter comparison, since filtering first loses no spacing the starter keeps. The five-arm table in the [denoiser study](../denoisers-118/README.md) uses 442. The references are fitted positions, so these figures describe agreement with them and say nothing about absolute accuracy.

Smoothing buys closer agreement, 0.374 to 0.222 px, and the starter's pipeline pays for it with 27 fewer measurable spacings. Filtering first keeps the agreement and gives back 19. It does not do this by admitting false detections: extra detections stay at 51 and precision moves from 0.927 to 0.929. The 15 added detections are all matched reference columns.

Per image ([per_image.csv](per_image.csv)): filtering first returns spacings in six frames (2, 3, 5, 6, 2 and 1) and leaves the count unchanged in the other four. In no frame does it measure fewer spacings than the starter's pipeline or raise the extra-detection count. Smoothing still costs something in both orders: 13 spacings that raw could measure are lost either way, and in frames 7, 8 and 9 the two orders give identical detections.

## 3 · The simulation control

![Recovered against imposed displacement for Ti-only and whole-column shifts](fig3-simulation.png)

Simulated SrTiO₃ along [001] with abTEM: 200 keV, 22 mrad convergence, HAADF detector 60 to 110 mrad, Lobato potentials, no aberrations, no source size, no noise, frozen phonons with Jauch and Reehuis amplitudes, four configurations in each of four blocks. The images are unfiltered. Recovered displacement is half the difference between the readings at +d and −d.

**The bias exists before any enhancement.** When Ti and O move together the readout returns the imposed shift within 1.3% at 5, 10 and 20 pm and at every thickness from 3.1 to 25 nm. When Ti moves and the oxygen in its column stays fixed, the readout returns less:

| Ti-only gain | 3.1 nm | 6.2 nm | 18.7 nm |
|---|---:|---:|---:|
| 5 pm | 0.77 (0.64–0.89) | 0.61 (0.52–0.69) | 0.67 (0.59–0.75) |
| 10 pm | 0.78 (0.68–0.88) | 0.61 (0.54–0.69) | 0.67 (0.60–0.75) |
| 20 pm | 0.84 (0.79–0.88) | 0.66 (0.63–0.70) | 0.71 (0.66–0.76) |

The image peak marks the mixed Ti–O column. It follows the projected Ti position only when the oxygen moves with it. All eight thicknesses are in [simulation.json](simulation.json).

Checks, all met:

- The wrapper re-rendered a saved whole-column scene and matched it within 3 × 10⁻⁸.
- The whole-column control was expected within 0.05 of 1. It lies between 0.992 and 1.013 at every magnitude and thickness.
- The new static whole-column renders match the archived 3.1 nm scenes within 1.4 × 10⁻⁷.
- This folder's code returns the thermal study's saved gains to within 10⁻¹².
- All 16 sites were found in every readout.

The open squares in the first panel are the archived static-slab values. The static slab reads 0.41 to 0.63 at 3.1 nm and swings with thickness, which is why the thermal values are the ones to quote. The three panels are the thicknesses that passed every registered gate in the [thermal study](../physics-118/README.md). Ti-only gains read 0.02 to 0.05 higher with 16 configurations. A Gaussian filter matched to the experimental frames lowers them by 0.013 to 0.022 ([smoothing check](../smoothing-118/README.md)).

## 4 · Do the warnings work without reference labels?

They need no labels. Whether they help depends on the data.

The [trust tool](../trust-118/README.md) reads the raw image and the smoothed image and nothing else. It looks at each raw spacing that has an endpoint with no partner after smoothing and either warns or clears it. A failure here is a spacing the raw image could measure that loses an endpoint in the starter's pipeline. A candidate counts as a failure when both raw endpoints match reference columns that are nearest neighbours. Every other candidate is a raw pair that was never a reference spacing, usually because one endpoint was a spurious raw detection, and a warning on it is a false alarm. Counts are from [warnings.json](warnings.json), which reads the tool's saved record. The fixed-threshold rule the app uses was scored after the registered ranking test, so these counts are post hoc ([POSTHOC.md](../trust-118/POSTHOC.md)).

| Cohort | Candidates | Failures | Caught | Missed | False alarms | Share of warnings that are false | Same share if it warned on everything |
|---|---:|---:|---:|---:|---:|---:|---:|
| Synthetic, 404 held-out parents | 136,505 | 23,660 | 22,144 | 1,516 | 49,178 | 69% | 83% |
| Wei, 94 images | 93,096 | 1,614 | 1,533 | 81 | 15,151 | 91% | 98% |
| Ten experimental frames | 53 | 32 | 32 | 0 | 21 | 40% | 40% |
| Sm-doped BiFeO₃ | 1,821 | 968 | 968 | 0 | 853 | 47% | 47% |

On the synthetic and Wei images the warnings catch 94% and 95% of failures and clear about half and four fifths of the candidates. Most warnings are still false alarms. On the ten experimental frames and the BiFeO₃ images the tool warns on every candidate, so it tells the user nothing that warning on everything would not.

So the app is best described as a **retrospective audit tool** with reference-blind warnings shown as exploratory. Three limits go with that:

- Its ranking did not beat every simple baseline by the registered margin, so no superiority is claimed.
- It was fitted on losses from the starter's order of operations. Section 1 shows 19 of the 32 experimental losses come from where the cutoff sits, so part of what it predicts is the cutoff.
- It gives no warning for a spacing that is kept but displaced.

## Limits

- Ten experimental frames from one dataset. Per-image differences are counts of a few spacings.
- Fitted references on experimental images. Known coordinates only on the synthetic set, which is procedural.
- The simulation is one material and one set of optics. Holding oxygen fixed while Ti moves is a controlled test and not a relaxed distortion.
- The starter finder only. The U-Net weights are not in the repo.

## Run

```
python -E -B frames.py    # failure example, per-image table, nesting, warnings
python -E -B sim.py       # imposed against recovered displacement, from saved renders
python -E -B figures.py   # the three figures
python -E -B verify.py    # hashes, then every JSON and CSV reproduced byte for byte
```

NumPy, SciPy and Matplotlib on CPU. Only `joint.py` needs the pinned abTEM runtime; its 21 renders are saved in `renders/`. Figures use FAUSans Office when it is installed and DejaVu Sans otherwise. The font is not stored here.

The crop adapts [ParticleLocSeg](https://doi.org/10.5281/zenodo.10887716) images, CC BY 4.0. The [starter](https://github.com/DL4EM/michack3-trustworthy-atoms) supplies the finder and the scoring rules.
