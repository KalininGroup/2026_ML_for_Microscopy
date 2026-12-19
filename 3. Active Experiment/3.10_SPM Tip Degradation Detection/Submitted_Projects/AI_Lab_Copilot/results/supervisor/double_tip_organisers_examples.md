# Double tip in the organisers' data (challenge 3.10): fact sheet

Figure: `double_tip_organisers_examples.png` (same folder). Made 2026-12-16 from the organisers' package only.
**Counts.** 30 of 150 training scans and 10 of 50 validation scans are labelled double tip (validation: counted from the labels only, not re-simulated or inspected).

**Where the label sits.** `data/release/train/manifest_train.json` (val: `data/release/val/manifest_val.json`), one record per scan.
`degradation_class: 3` means `double_tip` (`NOTATION.md`, class table); `onset_line` is the first line scanned with the second apex;
`tip_params.offset_nm = [du, dv, dz]` is its shift along the line, across lines, and how much lower it is; `tip_params.radius_nm` its radius. Example (other fields left out):
`{"scan_id": "scan_train_068", "degradation_class": 3, "onset_line": 108, "tip_params": {"offset_nm": [-2.0, -24.0, 0.5728494731434831], "radius_nm": 4.229617091471361}, "sample_category": "circular_fibers", "pixel_size_nm": 1.0, "first_observable_line": 108, "max_abs_D_nm": 2.2392187118530273}`
The images are the released recordings `data/gated/train/<scan_id>.afmr` (`height_trace`). Simulator: tip = maximum of two apex shapes (`code/simulator/tips.py`, `tip_kernel`), image = grey dilation of the surface (`twin.py`, `dilate_rows`). So a copy of each object appears at object + (du, dv), lowered by dz, wherever it is higher than what the main apex sees. Sign checked on the re-simulations.

**Ranking rule.** For the 26 double-tip training scans with a synthetic ("analytic") surface we regenerated the surface and simulated it with and without the second apex (same noise seed). score = (shift in px / object width in px) x min(1, largest "with minus without" after onset / surface relief).
Object width: surface thresholded at half height (between its 5th and 99.5th percentile); per connected object the largest inscribed-circle diameter; median over objects. Relief: the same percentile span. The 4 other scans (`sample_source` afMLevel or SimuScan: 001, 003, 004, 024) have no surface in the package: not ranked, no panel (d).

**Shown scans** (labelled values; px = image pixels; direction as displayed, line 0 at the top)

| row | scan | scene | pixel | onset line | shift | 2nd apex lower by | 2nd radius | object width | largest difference |
|---|---|---|---|---|---|---|---|---|---|
| rank 1 | scan_train_068 | circular_fibers | 1 nm | 108 | 24.1 nm = 24.1 px, up (du -2, dv -24) | 0.57 nm | 4.2 nm | 9 px | 2.2 nm |
| rank 2 | scan_train_072 | linear_fibers | 1 nm | 437 | 20.2 nm = 20.2 px, upper left (-11, -17) | 0.96 nm | 3.0 nm | 8 px | 2.0 nm |
| rank 3 | scan_train_031 | linear_fibers | 1 nm | 684 | 39.0 nm = 39.0 px, lower left (-36, +15) | 1.03 nm | 3.0 nm | 10 px | 1.4 nm |
| rank 4 | scan_train_051 | linear_fibers | 5 nm | 294 | 30.4 nm = 6.1 px, left (-30, +5) | 1.41 nm | 3.0 nm | 2 px | 1.6 nm |
| typical (rank 13) | scan_train_113 | beads | 1 nm | 144 | 25.3 nm = 25.3 px, up (-4, -25) | 2.26 nm | 2.6 nm | 59 px | 36 nm |

**What the eye sees** (our reading of panels b, c, d)
- 068: every ring has a second, complete ring 24 px above it, almost as bright (about 0.6 nm lower of 2.5 nm); before the onset the rings are single. A separate ghost copy.
- 072: each fibre has a parallel second fibre 20 px to the upper left, slightly dimmer (about 1 nm lower), with background between the two. A separate ghost copy.
- 031: each fibre has a clearly dimmer parallel copy (about 1.4 nm high against 2.5 nm) 39 px to the lower left. A separate ghost copy, the easiest to tell from a real object by its lower height.
- 051: fibres 2 px wide get a dimmer copy 6 px to the left; visible in the zoom, but in a crowded field and only a few pixels away, so in the whole image it looks like more fibres, not like an obvious ghost.
- 113 (typical): no separate copy. The beads (about 59 px wide) grow a bulge on the upper side and look elongated or like two fused beads, because the shift of 25 px is smaller than the bead.

**Can a separate copy exist at all?** Shift larger than the object width: 7 of the 26 ranked scans (021, 031, 051, 061, 068, 072, 102), all thin fibres 2.3 to 2.7 nm high. In 2 of the 7 (061, 102) the second apex never touches enough to matter (`first_observable_line: -1`, difference below 0.3 nm), and in 021 the copy is at most 0.7 nm high. That leaves 4 scans with a separate copy above 1 nm: the four shown.
In the other 19 the objects are wider than the shift (beads, bacteria, gratings: objects get wider or step edges double) or the scene is a film with holes (6 pores scans: holes shrink, there is nothing that can be copied). 4 of the 30 double-tip training scans have `first_observable_line: -1` (003, 052, 061, 102): labelled double tip, image practically unchanged.

**Not verified.**
- The 4 scans on real or SimuScan surfaces: width only estimated roughly from the recording before the onset. Shift exceeds it in 001 (5 px against about 4 px) and 024 (33 px against about 6 px, DNA loops look doubled after the onset in a quick look), not in 003 and 004. With these, at most 9 of 30.
- Re-simulation equals the released trace bit for bit in 25 of the 26 scans; in 061 one pixel differs by 3e-14 nm.
- Panels a to c have the row median subtracted for display; panel (d) is simulated, not measured. The "what the eye sees" lines are our judgement, to be checked by the readers.
