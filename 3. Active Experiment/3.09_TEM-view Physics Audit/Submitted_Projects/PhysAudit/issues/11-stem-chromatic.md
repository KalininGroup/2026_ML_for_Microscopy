STEM images and probe ignore chromatic aberration (Cc * dE)

**Team:** TEAM ONE
**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8`

## Summary
Increasing chromatic focal spread by `460×` (`1.65 Å → 759.2 Å`, via `Cc` and `dE`) leaves 200 kV graphene HAADF-STEM `2.13 Å` lattice amplitude unchanged (`1.001` vs. `0.047` theory) and the exported probe array bitwise invariant.

## Reproduce
See [findings/11-stem-chromatic/REPORT.md](../findings/11-stem-chromatic/REPORT.md) and `python findings/11-stem-chromatic/repro.py`.

## Suggested fix
In `js/sim.js`, average the incoherent STEM probe intensity over a Gaussian defocus distribution parameterized by `sim.focalSpread()`. Verified AI-authored patches: `results/unhobbled/locks/fable-61/{sonnet,opus,fable}.patch`.
