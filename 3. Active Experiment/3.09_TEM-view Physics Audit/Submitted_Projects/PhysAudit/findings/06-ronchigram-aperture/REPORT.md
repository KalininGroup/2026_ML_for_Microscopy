# Finding 06 · The Ronchigram export omits the active aperture and angular scale

**Team** TEAM ONE
**TEM-view commit** `54f8bba11a448ea0872020695580ede2923d27b8`
**Discovery** [Opus 5.5, tool record 33](../../results/native/opus.json), design H9. The original observation came during a different test. H9 registered a follow-up on gold at 10 and 40 mrad. The independent replay here changes specimen, angles, focus and accelerating voltage.

## Reproduce

Run `python repro.py` from this folder. Use `--write` to regenerate the data and figure. A minimal check with the public kit is below.

```python
import numpy as np
import temview_kit as tk
tem = tk.connect()
images = []
for angle in (12, 36):
    tem.set(mode="ronch", specimen="si", kV=200, defocus_nm=-130,
            corrector=False, realistic=False, convergence_mrad=angle)
    shot = tem.acquire()
    print(tem.state()["convergence_mrad"], shot.meta["state"]["alpha"], shot.meta["calibration"])
    images.append(shot.arrays["pattern"].copy())
print(np.array_equal(*images))  # True
```

![Two aperture commands compared with a through-focus control](figure.png)

## What should happen

The active aperture semi-angle sets the angular support of a circular aperture. The black-box hypothesis treated the reported probe setting as the active aperture. Source inspection later showed that the alignment view uses a separate setting. On a fixed angular grid its radius is proportional to the semi-angle. A 12 mrad aperture should span one third the radius of a 36 mrad aperture. At 80, 200 and 300 kV, with and without correction, the radius instead stays at 118.53 pixels and the calibration dictionary is empty. The reported state tracks all three commands, 12, 24 and 36 mrad.

**Could the software just be zooming?** Equal radii alone would allow that explanation. At a fixed fraction of the displayed aperture, a focus step changes the phase by magnitude
$|\Delta\chi|=\pi |\Delta f|\theta^2/\lambda$.
For a 10 nm step at 200 kV, the edge phase changes by 1.80 radians at 12 mrad and 16.23 radians at 36 mrad. Rescaling the axes to fill the screen would therefore change the angular texture of a nonuniform Ronchigram. The phase calculation predicts sensitivity, not a particular pixel intensity.

The [36 acquisitions](data.json) compare full 256 × 256 arrays. Both focus planes and their difference are **bit-identical across aperture commands** in all six configurations. Moving focus from −130 to −120 nm gives RMS changes of 0.396–0.618 in exported intensity units. The image responds to focus. The result is independent of the disc threshold and does not rely on locating individual speckle minima. A fixed-scale 12 mrad disc relative to the measured 36 mrad one would have a radius near 40 pixels, well above the resolution limit. The largest observed disc has over nine pixels of margin.

The [Valency record on crystalline Ronchigrams](https://doi.org/10.1016/j.ultramic.2017.03.021) supports the use of focus pairs to measure aberrations. The aperture and phase predictions above follow from paraxial wave optics. The paper does not specify the simulator's display convention.

## How much it matters

A user comparing probe-forming apertures sees exactly the same data after tripling the recorded semi-angle. Interpreting the edge as the reported angle gives two angular scales differing by a factor of three for the same feature. A fixed wide-angle alignment view can be useful, but it needs its own angular calibration and an explicit indication that the selected aperture is outside the measurement. The evidence establishes an unlabelled mismatch. It does not establish a unique true angular scale from texture alone.

## Suggested fix

**The separate aperture is intentional.** Source inspection after the evidence lock changed the diagnosis. In `js/techniques.js:53,71–81`, the aperture is `S.ronchAp` and the displayed half-range is 1.08 times that angle. The default 45 mrad alignment aperture gives a scale of 0.37969 mrad per pixel. The 118.53 px radius is correct. The STEM setting `alpha` is a different control. Neither the fixed-camera assumption in the original submission nor a demand for a different optical calculation survives this check.

The [metadata correction](../../patches/06-ronchigram-aperture.patch) changes `js/export.js:64–66` to export the aperture and angular sampling from the actual displayed array and identify the active control. It leaves the patterns unchanged. Run `python repro.py --check-fix` on a corrected copy to check the metadata against the measured radius to within 0.1 mrad. This test is intentionally distinct from the original model's failed radius prediction. No model earns a patch pass for this case.
