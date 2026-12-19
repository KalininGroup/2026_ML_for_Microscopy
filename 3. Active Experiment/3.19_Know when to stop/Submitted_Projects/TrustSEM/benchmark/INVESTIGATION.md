# Investigation: what we discovered (16 Dec)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers and statuses are unchanged.

pp = percentage points of error in the amount of carbide. "In the program" = it is part of the method that is delivered.

## Tests with the program
| Idea | What happened | In the program? |
|---|---|---|
| Per-pixel random forest with rank features | 11.82 versus 14.26 from guessing the mean | **Yes, it is the base** |
| Removing the rank | It moves more, it errs more (14.0 → 19.1) | No |
| Adding rank-free features alongside the rank ones | It follows each photo better; it makes AsCast worse | No (it remains as a finding) |
| Data from other microscopes, SE image, correcting the proportion | They made it worse | No |
| Rules for requesting the expensive image | They do not beat chance or only recognise the specimen | No |
| Doubt signals (agreement, stability, shape, edges, histogram, dwell) | None held up | No |
| Doubt of the joined model, on 24 new images | p = 0.22: not confirmed | No |

## Physics of the images (exploratory: with masks and counting dark pixels, not yet with the program)
- **12 zones, not 774:** the full dataset is the same 12 fields under many conditions.
- **Detector:** BSE 10.7 · SE 28.4 · InLens 32.1 pp. BSE sees the composition; the others, mostly the shape of the surface.
- **Voltage (BSE):** 5 kV 18.9 · 10 kV 12.4 · 20 kV 5.0 pp. In the same zone, 20 kV beats 5 kV in 88 % of the cases and
  10 kV in 68 % (in AsCast, 50 %). The explanation (less weight of the etched surface) is an assumption.
- **Two failures:** AsCast has black grooves from the etch around the carbide; the heat-treated (Q980) ones, a rough and dark background
  where the carbide is distinguished by being smooth.
- **Offset:** within a photo, darker = more carbide; what changes from photo to photo is where to start counting from.
- **Without seeing the answer:** the photos with two well-separated tones err less.

## Next step (untested)
"Two tones" as the program's doubt signal · 20 kV as another view · removing grooves and using smoothness · estimating the offset.

How to repeat it: `patterns.py`, `physics.py`, `physics_plots.py`. Figures in `results/patrones/`.

## Test with MicroNet (16 Dec)
Network pretrained on microscopy + the same random forest: **19.66 versus 13.96**. Within a specimen it works (IoU 0.64),
but it carries over worse from one specimen to another. It does not go into the program.
NOTE (Fable and MiMo): two things were changed at once, the features and the per-photo normalization. The conclusion holds only
for that configuration; it does not show that MicroNet or the networks are of no use.
