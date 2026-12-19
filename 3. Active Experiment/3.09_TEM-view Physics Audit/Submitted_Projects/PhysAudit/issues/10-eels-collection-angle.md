EELS metadata t_over_lambda ignores collection semi-angle beta

**Team:** TEAM ONE
**TEM-view commit:** `54f8bba11a448ea0872020695580ede2923d27b8`

## Summary
For 50 nm Si at 200 kV, sweeping `eels_beta_mrad` from 5 to 100 mrad shifts the simulated spectrum log-ratio from `0.342` to `0.572` (consistent with Malis λ(β)), while `meta["calibration"]["t_over_lambda"]` stays fixed at `0.434` (`+27.1%` error at 5 mrad, `−24.1%` at 100 mrad).

## Reproduce
See [findings/10-eels-collection-angle/REPORT.md](../findings/10-eels-collection-angle/REPORT.md) and `python findings/10-eels-collection-angle/repro.py`.

## Suggested fix
In `js/export.js:85`, export the β-scaled `tau` computed by `sim.eelsModel` (`js/sim.js:1335`) instead of the fixed-20 mrad `site.tau`. Verified AI-authored patches: `results/unhobbled/locks/sonnet-72/{sonnet,opus,fable}.patch`.
