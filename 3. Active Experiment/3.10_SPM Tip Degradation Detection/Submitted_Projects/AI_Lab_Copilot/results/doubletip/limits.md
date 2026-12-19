# Double-tip check: limits

2026-12-16. Code: `copilot/doubletip/` as committed in `264c3bd`. Simulation only; no real scan with a double tip was tested.

**What can be claimed:** on scenes of isolated sharp objects, the check finds a second tip apex and gives its shift (dx, dy) and
its height difference. Agreed test (`bench_400_423.csv`, seeds 400-423, run once): 24 of 24 found, no false find in 24 scans
with an unchanged tip and 24 with a blunted tip.

**Why the tip error there is so small (median 0.11 nm, nominal tip 4.87 nm):** the true second apex has the 2 nm radius and the cone
angle that the method assumes. The shape of the second apex is assumed, not measured.

Cases outside that test, 12 development scans each (seeds 1200-1211, constant scan speed):

| Case | Reported | What it means |
|---|---|---|
| Both apexes 2 to 6 nm radius | 11 of 12 | Shift within 0.25 nm and height difference within 0.4 nm, except in the one swapped scan. Tip error median 3.7 nm (nominal 6.6 nm), because the second apex is drawn too sharp. |
| Double tip on rough silicon | 0 of 12 | No isolated objects, so nothing to compare. No report does not mean a single tip. |
| Debris on the tip | 1 of 12 | Debris can draw second images too. The check cannot tell it from a second apex. |
| Pillar gratings, tip blunted or not | 0 of 12 | No false find. |
| Rough silicon, unchanged tip | 0 of 12 | No false find. |

Further limits:

- **Nearly equal apexes:** main and second apex can be swapped. Seen in 1 of 12 scans of the first row (true height difference 0.17 nm).
- **Short shifts:** the two images must show as separate peaks. Below about 4 nm this is not expected to work (not tested; the
  shortest shift tested was about 5 nm). The one miss in the first row had a shift of 8.5 nm and blunt apexes.
- **Delay:** at least four doubled objects are needed. In the agreed test the report came 31 to 111 lines after the change.
- **Start line:** the reported first line is the first doubled object, 0 to 40 lines after the true change in the agreed test.
- **Double from the start:** a tip that is double from line 0 is not reported, because objects without a second image must come first.
- **Scan speed:** the agreed test ran at constant speed. With the demo's speed planner, 8 of 8 development scans were found.

The development scans were made with throwaway scripts that are not in the repo; the agreed test can be rerun with
`python -m copilot.doubletip.bench 400 424`.
