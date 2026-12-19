# Challenge 5: sample, instrument or beam?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Advanced-EM/TEM-view-hackathon-2026/blob/main/notebooks/05_sample_instrument_beam.ipynb)

Something in the image changed. Is it the specimen, the microscope, or the damage your own beam is doing? Getting
this wrong means publishing an artifact as a discovery, or chasing a discovery as an artifact. Microscopists settle
it with a few moves: shift the stage and see what follows, then look at whether a change stops or keeps going.
Write the code that does the same.

## Data

`data/series/` holds 90 TEM series; `data/cases.csv` lists them. Each `.npz` has:
- `frames`: 5 frames of 112 × 112 pixels, in counts (Poisson noise), taken 2 s apart;
- `stage_nm`: the logged stage position of each frame, relative to the first (the readout has ~0.02 nm of error).

`cases.csv` gives the specimen, kV, pixel size, dose rate and counts per pixel. The 30 `dev` cases have their labels
in `data/dev_labels.csv`, and the 60 `test` cases are unlabelled. The classes are balanced.

| Origin | What happens |
| --- | --- |
| `sample` | nothing but the specimen: everything follows the logged stage moves |
| `instrument` | the microscope or detector: a focus step, an astigmatism step, drift the stage log doesn't show, or a detector defect that stays in the frame |
| `beam` | the specimen changes with accumulated dose: radiolysis or knock-on damage |

Graphene (`gr`) and apoferritin in ice (`bio`) occur in all three classes, so the specimen name can't decide them.
UiO-66 (`mof`) only occurs as `beam`, and Au, Si and SrTiO₃ never do: in those cases knowing your materials is
fair.

## Submit and score

`predictions.csv` has the columns `case, origin`.

```bash
python baseline.py data predictions.csv
python score_origin.py predictions.csv TRUTH.csv   # organizers hold TRUTH.csv
```

The score is the macro-F1 (× 100) over the test cases, averaged with the same score on the contested specimens
alone.

| Reference | Score |
| --- | --- |
| always `sample` | 15.5 |
| the most common origin per specimen | about 34 |
| public baseline (`baseline.py`, rules from registration) | 50.2 |

The baseline finds most instrument and beam cases, but it calls many real specimens "instrument". That's the place
to start.

## What we want to learn

- **Which rules generalize:** methods you can explain beat a black box of the same score, and the jury will ask.
- **How little data decides a case:** how many frames do you need?
- **Where you can't tell:** a method that says "not sure" honestly is useful on a real microscope.

**Bonus (judged):** report the onset frame or the kind of artifact, or test your method on real series.

## What this data can't tell you

- Detector defects (hot pixels, a column of different gain) are added after simulation. TEM-view has no detector
  model for them.
- Charging, stray fields and contamination that grows under the beam are not simulated.
- In TEM-view, dose accumulates per session rather than per area, so damage follows the stage to neighbouring
  specimen. The stage moves here are small to keep that effect small.
- Data from one simulator can teach a model that simulator's signature. A score here is not proof that a method
  works on real data.
