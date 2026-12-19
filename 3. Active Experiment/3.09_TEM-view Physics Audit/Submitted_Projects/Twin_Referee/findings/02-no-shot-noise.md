# Finding: scripts get noise-free images at any dose, even in realistic mode

**Team:** Twin Referee
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8

## Reproduce

```python
import numpy as np
import temview_kit as tk
tem = tk.connect()

# "realistic" is documented as "shot noise and real detectors". Compare half an electron per square angstrom with 20000.
for name, s in {"TEM image": dict(mode="tem", specimen="au", fov_nm=10), "STEM image": dict(mode="stem", specimen="sto", fov_nm=4),
                "diffraction": dict(mode="diff", specimen="sto"), "4D-STEM": dict(mode="4d", specimen="sto", fov_nm=2)}.items():
    tem.set(kV=200, realistic=True, **s)
    out = []
    for dose in (0.5, 20000):
        tem.set(dose=dose)
        a = tem.acquire()
        out.append(next(np.array(a[k]) for k in ("image", "pattern", "datacube") if k in a.arrays))
    print(f"{name:12} identical at 0.5 and 20000 e/A2: {np.array_equal(*out)}")
tem.close()
```

Prints:

```
TEM image    identical at 0.5 and 20000 e/A2: True
STEM image   identical at 0.5 and 20000 e/A2: True
diffraction  identical at 0.5 and 20000 e/A2: True
4D-STEM      identical at 0.5 and 20000 e/A2: True
```
The X-ray counts are drawn at random and the twin exposes no seed, so the last line moves between runs: over five runs it ran from 1.24 to 1.28, always above the 1.20 limit. The two diffraction lines repeat exactly.

## What should happen

Electrons arrive one by one, so an image recorded with N electrons per pixel has a relative noise of at least 1 / sqrt(N)
([Lee et al. 2014](https://pubmed.ncbi.nlm.nih.gov/24566042/)). At 20 electrons per square angstrom and 0.45 A pixels that is 50 % or more. TEM-view returns 0.

## How much it matters

Anything that learns from this data learns that dose does not matter. We ran the organisers' own autofocus example
(`challenges/02-auto-alignment/baseline_submission.py`, unchanged, seeds 1 to 10, a fresh microscope each time):

| Dose (electrons per square angstrom) | 0.5 | 2 | 5 | 10 | 20 | 50 | 400 | 20,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TEM-view as supplied | 10/10 | 10/10 | | 10/10 | | 10/10 | 10/10 | 10/10 |
| with the noise fix only | | 0/10 | 6/10 | 10/10 | 10/10 | 10/10 | 10/10 | |
| with all six fixes | | 0/10 | 0/10 | 5/10 | 10/10 | 10/10 | 10/10 | 10/10 |

As supplied it succeeds at every dose, and returns the same ten scores at 0.5 as at 20,000. With the noise put back the same routine
fails at 2 and is reliable from about 10 to 20, which means an agent tuned on this twin would choose a dose at least twenty times too
low. The organisers' own scorer gives the same answer: `evaluate.py --task tem-focus-stig --seeds 1-10` scores 10/10 as supplied at
0.5, and 0/10 at 2 and 10/10 at 10 once the noise is back (`scripts/autofocus_at_dose.py`, `evidence/autofocus_official_scorer.json`).

Challenge 2 scores alignment routines on this data, so they are all tested in a microscope without noise. X-ray, energy-loss and hologram
data do respond to dose.

## What TEM-view says about it

The scripting reference describes `realistic` as "shot noise and real detectors", and the README says an export holds "what the detectors
recorded". The noise is added only when the picture is drawn on the screen.

## Suggested fix

`collectData()` in `js/export.js` hands over the expected image. The display code (`js/render2d.js`) already has the right formula for the
electrons per pixel. The patch applies it to TEM images, STEM images and diffraction patterns in realistic mode. 4D-STEM, CBED and the
Ronchigram still need the same line, which is why 4D-STEM stays identical below.

Patch: [`fixes/02-scripts-get-shot-noise.patch`](../fixes/02-scripts-get-shot-noise.patch). With all six fixes in place, the script above prints:

```
TEM image    identical at 0.5 and 20000 e/A2: False
STEM image   identical at 0.5 and 20000 e/A2: False
diffraction  identical at 0.5 and 20000 e/A2: False
4D-STEM      identical at 0.5 and 20000 e/A2: True
```
