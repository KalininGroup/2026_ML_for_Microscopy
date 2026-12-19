# Finding: energy spread never blurs the scanning probe

**Team:** Twin Referee
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8

## Reproduce

```python
import numpy as np
import temview_kit as tk
tem = tk.connect()
good = tem.profile()

# A lens and gun with a focal spread several times larger must blur a scanned image at 80 kV.
for detector in ("haadf", "adf", "abf", "bf"):
    im = []
    for Cc, dE in ((1.2, 0.7), (3.0, 1.5)):                        # mm, eV
        tem.set_profile({**good, "Cc": Cc, "dE": dE})
        tem.set(mode="stem", specimen="sto", kV=80, fov_nm=3, detector=detector, convergence_mrad=30, defocus_nm=0)
        im.append(np.array(tem.acquire()["image"], float))
    print(f"{detector:5} image identical: {np.array_equal(*im)!s:5}  contrast {im[0].std() / im[0].mean():.3f} -> {im[1].std() / im[1].mean():.3f}")
tem.close()
```

Prints:

```
haadf image identical: True   contrast 0.818 -> 0.818
adf   image identical: True   contrast 0.670 -> 0.670
abf   image identical: True   contrast 0.083 -> 0.083
bf    image identical: False  contrast 0.056 -> 0.003
```


## What should happen

Electrons of different energy focus at different heights, so chromatic aberration and energy spread widen the probe and lower the contrast
of HAADF images ([Kuramochi et al. 2009](https://pubmed.ncbi.nlm.nih.gov/19818560/)). Wave optics averaged over the focal spread says the SrTiO3 lattice should lose 79 % of its contrast
at 80 kV when Cc goes from 1.2 to 3 mm and the energy spread from 0.7 to 1.5 eV. TEM-view's HAADF image does not change by a single bit.

The twin also disagrees with itself: the bright-field image from the same probe loses almost all its contrast, as it should.

## How much it matters

Scanning at 80 kV looks much better than it would be. Even with the twin's own default lens, the lattice contrast is 0.82 where the corrected
probe gives 0.52. The choice between a cold gun, a monochromator and an ordinary gun, which is mostly about this effect, makes no
difference on this twin.

## What TEM-view says about it

The README's table of instrument parameters lists energy spread and Cc under "TEM, in-line holography" and not under STEM, so this is a
documented choice. It is still not how a probe behaves.

## Suggested fix

`computeSTEM()` in `js/sim.js` builds one perfectly monochromatic probe for the annular detectors. The patch adds up the probes over the focal
spread that `focalSpread()` already calculates for TEM.

Patch: [`fixes/04-energy-spread-blurs-the-probe.patch`](../fixes/04-energy-spread-blurs-the-probe.patch). With all six fixes in place, the script above prints:

```
haadf image identical: False  contrast 0.519 -> 0.152
adf   image identical: False  contrast 0.423 -> 0.128
abf   image identical: False  contrast 0.077 -> 0.053
bf    image identical: False  contrast 0.056 -> 0.003
```
