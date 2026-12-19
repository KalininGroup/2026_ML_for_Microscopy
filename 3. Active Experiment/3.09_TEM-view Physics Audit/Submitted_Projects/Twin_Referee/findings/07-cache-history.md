# Finding: in one session, an image can depend on what was simulated before

**Team:** Twin Referee
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8

This finding is outside the 14 laws. It answers the challenge's question under "Scripting and challenges": do the knob readings and
the true state ever disagree in ways a user cannot see? Our 3.7 entry ([calibrate, then cross-examine](https://github.com/tammy357/microscopy-challenge-3.7))
found it when its calibration of the magnification stalled.

## Reproduce

```python
import numpy as np
import temview_kit as tk

# One TEM image of gold at two magnification calibrations 9e-5 apart, asked for in a single session and in new sessions.
def image(tem, mag):
    tem.set_profile({**tem.profile(), "magCal": mag})
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, defocus_nm=-90, dose=400)
    return np.array(tem.acquire()["image"], float)

def new_session(mag):
    tem = tk.connect()
    out = image(tem, mag)
    tem.close()
    return out

tem = tk.connect()
image(tem, 0.96876)
same_session = image(tem, 0.96885)       # asked for right after 0.96876, in the same session
tem.close()
lower, right, right_again = new_session(0.96876), new_session(0.96885), new_session(0.96885)

print(f"two new sessions give the same image at 0.96885: {np.array_equal(right, right_again)}")
print(f"the same session returns the 0.96876 image instead: {np.array_equal(same_session, lower)}")
print(f"the right image differs from it by up to {100 * np.abs(right - lower).max() / right.mean():.1f} % of the mean intensity")
```

Prints:

```
two new sessions give the same image at 0.96885: True
the same session returns the 0.96876 image instead: True
the right image differs from it by up to 2.7 % of the mean intensity
```

(`findings/reproduce/07_cache_history.py`, a few seconds.)

## What should happen

A simulator's output should depend only on its settings. Here the profile says magCal 0.96885, and the image is the one for 0.96876,
bit for bit, because 0.96876 happened to be simulated first in that session. Nothing on screen or in the returned calibration shows it.

## How much it matters

In one image the error is small: magnifications that share a cache entry differ by at most about 1.1e-4 at a 20 nm field, which
changes distances across the 20 nm field by at most about 0.02 Å. Ordinary use never meets it, because the field-of-view control moves in large
steps.

Calibration and optimisation do meet it, because they change the magnification by exactly such tiny amounts. The misfit then moves in
flat steps about 1.1e-4 wide for TEM images (4.5e-4 for a 5 nm STEM field), a local optimiser stops on whichever step edge it reaches,
and other parameters bend to fit the wrong field. In our 3.7 entry this cost a factor of about 70 in the accuracy of the magnification:
on six synthetic instruments with known answers, magCal came back with errors of 5e-5 to 3.6e-4 in one long-lived session, and within
1e-6 to 5e-6 with a new session for every magnification. Measured against the challenge-1 TEM focal series of one of them, the same
settings gave misfits that differed by up to about 3000 in Poisson deviance depending on the history
([3.7 README](https://github.com/tammy357/microscopy-challenge-3.7#a-trap-in-the-twin-found-by-our-own-synthetic-test),
`results/cache_demo.json` and `scripts/cache_demo.py` there).

Anyone who fits a profile to data with TEM-view, which is what challenge 1 of the kit (3.7 of the hackathon) asks for, or who gives an
agent fine control of the magnification, gets results that depend on the order of their calls.

## Suggested fix

`maps()` in `js/sim.js` (line 226 at this commit) builds the cache key for projected potentials with `opts.dx.toFixed(4)`, the pixel
size rounded to 1e-4 Å, and the pixel size is `fov · 10 · magCal / 224` Å. Keying with the full-precision value (for example
`opts.dx.toPrecision(12)`) makes every call compute the potential for the magnification it asks for. Rounding the pixel size itself
before building the potential would also make the output depend only on the settings, at the cost of the small steps. Until it is
fixed, starting a new session whenever the magnification changes avoids it, which is what the 3.7 entry does (`calib37/twin.py`).
