Low-order Bragg spot intensities increase with temperature in SAED

**Team:** TEAM ONE
**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8`

## Summary
Heating Au `[001]` from 10 K (`lhe`) to 900 K (`heat`) increases integrated SAED `(200)` intensity by `+19.6%` (`1.000 → 1.196`) and `(220)` by `+4.6%`, contradicting Debye–Waller damping.

## Reproduce
See [findings/09-debye-waller/REPORT.md](../findings/09-debye-waller/REPORT.md) and `python findings/09-debye-waller/repro.py`.

## Suggested fix
In `js/sim.js`, `projectMaps` splats thermally broadened atoms as unit-peak Gaussians rather than area-conserving Gaussians, causing projected potential to grow with temperature. Verified AI-authored patches: `results/unhobbled/locks/sonnet-33/{sonnet,opus,fable}.patch`.
