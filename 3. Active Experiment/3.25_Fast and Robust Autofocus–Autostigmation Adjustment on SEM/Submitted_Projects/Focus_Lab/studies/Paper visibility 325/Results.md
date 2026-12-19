# A sharper patch did not solve autofocus on simulated paper

17 December 2026 · Private Challenge 3.25 study · EDMORE first-order renderer

**Keep the full frame.** On eight new fields of one simulated paper specimen, the automatic crop cost four exact stops and saved no images. Even with hindsight, 43 of 64 starts failed for every tested region, including the full view. On the other seven simulated templates, the automatic crop gained one stop. We have no evidence of improvement on new physical specimens.

## Closed-loop results

Each start had a 25-image cap, including the initial and final 250k images. The same classical search tuned at 500k with half display gain and small one-axis moves. All methods had the same starting offsets and reference. Exact means the final focus and both stigmators matched the hidden nominal wide-view setting. The controller received image features and relative commands. It did not receive target coordinates, depth or a specimen label.

| Image region | Paper exact | Paper mean images | Other templates exact |
|---|---:|---:|---:|
| Full frame | 7/64 | 24.23 | 55/56 |
| Strongest after estimated noise correction | 3/64 | 24.23 | 56/56 |
| Strongest without correction | 5/64 | 24.33 | 56/56 |
| Centre | 3/64 | 23.44 | 55/56 |
| Seeded random | 6/64 | 23.55 | 49/56 |
| Weakest | 2/64 | 24.05 | 53/56 |
| Crop only on low signal | 3/64 | 24.25 | 55/56 |

The automatic method gained two starts and lost six against the full frame. It won one field, tied five and lost two. Its 4.69% success rate also fell below the exact uniform average across the nine crops, 33/576 or 5.73%. Only the protection against losses on other templates passed the [decision rule](decision.json). The best region chosen after scoring could reach 20/64, or 21/64 with full frame also available. That upper bound covers these fixed regions and this controller only.

Full-frame search reached the target in 13 starts and ended there in seven. Of 57 misses, 51 never visited the target. Focus alone was correct in 16 starts and both stigmators in 13. Automatic cropping reduced these numbers to nine and five. A low-signal warning covered 54 starts including all seven full-frame successes. All ten unflagged paper starts failed. Do not treat this warning as a confidence score.

See [paper](paper_arms.csv), [other templates](other_arms.csv), [all paper starts](paper_paired.csv), [paired changes](effects.csv), [warnings](warnings.csv) and [field checks](field_checks.csv).

## What the simulator shows

Diagnostic fields 0 and 1 are the two previously tested sites. Diagnostic fields 2 through 9 correspond to new policy fields 0 through 7. A focus step is 3 µm. Each sweep kept the reference fixed and changed only the depth used for blur. The input texture and shading matched byte for byte. The first noisy draw matched EDMORE at each pose. The 16 draws measure noise sensitivity within a scene.

- **Depth can reverse the preferred focus.** In new policy fields 3, 4 and 5, another axial neighbour beat the nominal setting on clean images. Holding the blur depth constant at the nominal value restored a positive local margin in all three. The clean through-focus maxima were at +4, −5 and −5 steps on the native sweep. The last two hit the edge of the tested range. The full controller scored 0/24 across those fields. This intervention identifies a contribution of depth in the renderer. It does not show that removing depth would fix every trajectory.
- **Weak contrast makes single images unreliable.** At old site 1, the central 90% of depths spanned 0.24 µm. The clean signal standard deviation was 0.31 times the estimated noise standard deviation. The nominal score exceeded all six axial neighbours on only 9 of 16 noisy draws. At new policy field 1, the clean local margin was +9.13%, yet the noisy mean margin was −0.28% and only 2 of 16 draws won. Flattening alone cannot make such images dependable.
- **Clipping can change the ranking.** At old site 0, the central 90% spanned 13.87 µm. The clean six-neighbour margin was +0.97%. Clipping 3.99% of pixels at nominal changed it to −11.49%. Rounding to 8 bits barely changed it further. This is a local axial comparison. A diagonal pose already beat nominal on the clean 27-pose grid.
- **No general directional explanation emerged.** Only four of ten native noisy full-frame fits passed the curvature checks. The weakest direction varied. A numerical peak or poor quadratic fit cannot establish a second physical plane or prove the proposed directional ridge.

The largest change in central reference between wide and narrow paper views was 0.052 µm, far below one step. The largest across all fields was 1.26 µm on cubes. The evaluator kept the original reference in every comparison.

[Full-frame diagnostics](mechanisms_full.csv) · [all fits](mechanisms.csv) · [depth and texture](depth.csv) · [display controls](display_margin.csv) · [numerical sensitivity](sensitivity.csv)

## Scope and reproducibility

Before scoring, [the protocol](Protocol.md) and 89 local file hashes fixed the comparison. The private design and review logs remain in the working archive. Both calls returned Claude Fable 5.2. We requested xhigh. The provider did not echo effort. Claude read the supplied evidence text and did not open files or rerun code. We adopted the full nine-region comparison and local noise estimates. We retained all fields and kept the tuning sequence fixed to isolate the choice of region.

After the freeze, audit.py summarized the recorded choices. Two exploratory checks separated clipping from rounding and compared native depth bins against interpolation over 16 and 32 intervals. All three calculations selected the same clean focus step at all ten sites. Neither check changed the controller or its scores. These tests reuse known procedural models. There is one paper model, eight starts per site and no independent physical validation. Do not pool these results with SEM-FASTGym or interpret requests as elapsed time.

The original workspace retains the simulation setup and private replay scripts. This repository includes the recorded summaries, analysis code and decisions.

**Next test.** On a separate set of locations, compare full-frame search with a rule that requests a repeat only when the leading settings are indistinguishable. Charge repeats within 25 images. Test whether the rule can distinguish unstable measurements from a stable peak at the wrong depth. For the latter, obtain a definition of the intended plane before treating sharper images as better calibration. Do not select a threshold on these sites and then call them independent validation.

