---
name: write-microscope-skill
description: Format, rules, scoring and a template for writing a microscope skill file (Challenge 3.13 skill factory) that runs on the TEM twin without any LLM. Load before writing or repairing a skill.
---

# Writing a microscope skill

## The file

One Python file:

```python
SKILL = {"name": "<task>", "task": "<task>", "instrument": "TEM",
         "description": "...", "parameters": {...}}

def run(microscope, **params) -> dict:
    ...
```

`SKILL["task"]` must be the exact task name. `run` receives the task's parameters (e.g. `size_nm`, `aspect`,
`region_nm`) as keyword arguments; accept `**_` for anything extra. Return a dict (the task table says what it
must contain, e.g. `{"positions_nm": [...]}` or `{"count": n}`).

## Rules

- Only vendor AutoScript calls on `microscope` and plain Python: numpy, scipy, scikit-image. See the
  `autoscript-api` skill for the verified calls.
- No `twin.*`, no `configuration` object, no `auto_functions`, no LLM, no network, no imports of mlm3/tem_twin3.
- No values tuned to one seed or specimen: the skill is scored on unseen seeds and, for find_particles and
  raster_count, unseen specimens.
- Find the answer by measuring (images), as on a real microscope. Knob READ-BACKS (defocus, stage Z, aperture
  position) are relative: their zero is not the answer, so a skill that just sets a knob to 0 (or to any fixed
  value) without measuring is not accepted. The practice setup does not hand the answer over that way either.
- Leave the microscope as you found it where it does not matter for the task (magnification, intensity,
  tilt back to 0).

## Score

success rate ÷ (1 + mean run time / 300 s). A 100 % skill that takes 100 s scores 0.75; at 30 s, 0.91.
So: as few and as small images as give the needed precision; coarse first, then fine.

## Debugging

You cannot run code yourself. The factory runs your skill on the twin and sends back: errors, everything your
skill PRINTED, and the ground-truth check. So print short, useful lines: the values you measure, the positions
you set and read back, the decisions you take. Verify each actuator move by reading it back.

If an actuator seems to have no effect, print the readback and a measured image change around the move, so the
next round shows what happened.

## Answer format

Think as needed, then give the COMPLETE file in ONE ```python block, nothing after it.

## Checklist before answering

1. SKILL dict with the exact task name; `def run(microscope, **params)`.
2. Only allowed imports; no forbidden calls.
3. Units: metres and radians.
4. Full StagePosition on every stage move; read back after moves.
5. Returns the dict the task needs.
6. Prints measured values and decisions.
7. Fast: small frames, few of them.

## Template (a skill that passed: TEM autofocus by the contrast minimum, 100 % on 5 seeds, ~100 s)

```python
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Focus by minimising normalised image contrast; coarse-to-fine with parabolic refinement.",
         "parameters": {"span_um": 7.0, "size": 256, "exposure": 0.1}}


def _contrast(m, size, exposure):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exposure).data.astype(float)
    b = size // 8
    im = im[b:-b, b:-b]
    return float(im.std() / max(abs(im.mean()), 1e-9))


def _scan(m, f, zs, size, exposure):
    cs = []
    for z in zs:
        f.defocus = float(z)
        cs.append(_contrast(m, size, exposure))
    cs = np.array(cs)
    i = int(np.argmin(cs))
    best = float(zs[i])
    if 0 < i < len(zs) - 1:
        y0, y1, y2 = cs[i - 1], cs[i], cs[i + 1]
        den = y0 - 2 * y1 + y2
        if den > 0:
            best = float(zs[i] + np.clip(0.5 * (y0 - y2) / den, -1, 1) * (zs[1] - zs[0]))
    return best, i


def run(m, span_um=7.0, size=256, exposure=0.1, **_):
    f = m.optics.focusing.tem
    centre = float(f.defocus)
    for k, (span, n) in enumerate([(span_um * 1e-6, 15), (1.2e-6, 9), (0.28e-6, 7)]):
        zs = centre + np.linspace(-span / 2, span / 2, n)
        centre, i = _scan(m, f, zs, size, exposure)
        print(f"round {k}: centre {centre*1e9:.0f} nm (idx {i}/{n-1})")
    f.defocus = centre
    return {"defocus_m": centre}
```
