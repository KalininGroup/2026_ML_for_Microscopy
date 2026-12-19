---
name: autoscript-api
description: Verified Thermo Fisher AutoScript TEM API calls (names, units, gotchas) for writing microscope skills that run on the TEM twin. Load before writing or repairing any microscope skill.
---

# AutoScript TEM API: verified cheat sheet

The skill receives `microscope` (call it `m`), an already connected `TemMicroscopeClient`. Names below were
checked in the installed library (`autoscript_tem_microscope_client`) or in skills that passed the bench.

## Imports

```python
from autoscript_tem_microscope_client.enumerations import CameraType      # CameraType.BM_CETA
from autoscript_tem_microscope_client.structures import StagePosition, Point
```

Camera types available: BM_CETA (use this), BM_EMPAD, BM_FALCON, EF_CCD, EF_CETA, EF_EMPAD, EF_FALCON, FLUCAM, SH_EMPAD.

## Units

Everything is SI: metres, radians, seconds. Stage x/y/z in metres, tilts a/b in radians.

## Images

```python
img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exposure_s)   # size e.g. 256, 512, 1024
data = img.data.astype(float)                                                   # 2D array
px = float(img.metadata.binary_result.pixel_size.x)                              # metres per pixel
```
Cost: a frame without atoms (meso level) takes 1-5 s; with atoms (>= 660 kx at 1024 px) 7-45 s.
Small frames (256 px, 0.1 s) are often enough and much faster.

## Stage

```python
p = m.specimen.stage.position            # StagePosition: p.x, p.y, p.z (m), p.a, p.b (rad)
m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y, z=new_z, a=p.a, b=p.b))
m.specimen.stage.relative_move(StagePosition(...))
```
- Fields of the position read back can be `None` (likely the beta tilt `b`): use `p.b or 0.0` (same for the
  others) before `float()` or arithmetic.
- ALWAYS pass the full position (x, y, z, a, b). `absolute_move(StagePosition(z=...))` alone left Z unchanged.
- ALWAYS read the position back after a move and print it; do not trust a move you did not verify.
- Limits: x, y ±1000 µm; z ±375 µm; a ±70°; b ±30°.

## Optics

```python
mags = list(m.optics.magnification.available_values)    # MagnificationData, each has .nominal (e.g. 200000)
m.optics.magnification.value = mags[i]                   # assign one of the listed values, not a number
m.optics.focusing.tem.defocus = -60e-9                   # objective defocus, metres (read and write)
m.optics.intensity = 0.45                                # condenser (C2) setting, float; spreads/converges the beam
m.optics.deflectors.beam_shift = Point(x, y)             # metres; read gives a Point
m.optics.deflectors.image_shift = Point(x, y)            # metres
ap = m.optics.aperture_mechanisms.C2                     # capital C
ap.position = Point(p.x + dx, p.y + dy)                  # metres; read gives a Point
```

- `m.optics.beam_diameter` does NOT work on the twin (a Talos, two condenser lenses): it raises
  "BeamDiameter is only available on systems with three condenser lenses". Use `m.optics.intensity` to spread or
  converge the beam, and measure the beam size on a camera image.

## How the twin behaves (measured by people with their own probes)

- The jury's bench does not reset stage Z, intensity, beam/gun shift, the focus knob (except for autofocus) or the
  C2 aperture: they stay as the previous program left them. Set every knob your method needs yourself at the start
  (intensity, defocus, magnification) and restore it at the end (`finally`).
- Intensity 0.0 = wide beam filling the view. Around 0.45 = crossover: the camera shows the beam spot, not the
  specimen. At high magnification (e.g. 190 kx) a wide beam gives only a few counts per pixel: print the image mean
  first; if it is a few counts, the image is noise (raise the intensity, expose longer).
- Cross-correlated image shifts are junk at the lowest magnification (7300x, 8 µm field): two images without any
  move differ by 20-40 px. At 20000x < 1 px (rare outliers: use the median of 3); at 59000x 0.3 px. Measure the
  noise (same measurement twice, nothing changed) at the magnification you plan to use.
- Phase cross-correlation (`skimage.registration.phase_cross_correlation`) with the mean subtracted, a Hann window
  and `upsample_factor` 10-20 on 512 px frames was precise enough above 10 kx.
- The thin carbon film is almost invisible near focus: shift measurements on it need a large TRUE defocus
  (= defocus knob + stage height error): |true defocus| >= ~30-50 µm gave repeats within a few nm, -34..+21 µm gave
  200-300 nm scatter. The knob goes to about ±30 µm. Image contrast (std/mean) does not show this; the spread of 3 repeated
  measurements does. Find out WHEN a measurement is good before building a method on it.

## Python pitfalls seen in runs

- numpy 2: `np.cross` of 2D vectors raises an error; compute `a[0]*b[1] - a[1]*b[0]` instead.

## Forbidden in a skill (the factory rejects these)

- any `twin.*` string and the server `configuration` object (twin-only back doors);
- `m.auto_functions...` (e.g. run_aperture_centering, autofocus): the skill must do the procedure itself;
- imports of `mlm3`, `tem_twin3`, `emtwin`, LLM or network libraries.

## Looking up a name you are not sure of

Print `dir(obj)` in the skill (the output comes back to you), or check the library source in
`.venv/Lib/site-packages/autoscript_tem_microscope_client/` (e.g. `tem_microscope/optics/_deflectors.py`).
