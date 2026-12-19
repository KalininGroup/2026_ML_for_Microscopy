# Real-image truth for the harness (Varrun)

Task from Brendan (2026-12-17): give the harness true values measured on real sandbox images, so a bias like the one fixed
in PR #12 (fake features drawn ~10 % too wide) shows up. This file records only what was actually done.

## 1. Fixtures recorded, seed 1 (2026-12-17)

`PYTHONPATH=src uv run python scripts/record.py --seeds 1` (the `PYTHONPATH=src` is needed; without it the script stops at
import). soimems, photonic, asic, metalens: 46 frames each, 155 requests, 110-125 s, no touch alarms.
In `fixtures/<specimen>/1/`, not in git.

**What the replay can show.** Offline, a fixture is replayed from two stitched maps: L0 covers the whole stage at 413 nm/px,
L1 covers x -94..94, y -70..70 um at 62 nm/px. Any other view is made by enlarging those maps.

| Target | In L1? | Detail available offline |
|---|---|---|
| MEMS fingers (right comb, x 34-100 um) | yes | finger 3.3 um = 53 px: measurable |
| Metalens pillar field (x ~283 um) | no | pillar 0.24 um = 0.6 px: not measurable |
| Grating teeth (x ~ +-509 um) | no | period 0.93 um = 2.2 px: not measurable |
| Cladding window (x ~250, y ~-400 um) | no | heights need a tilted view: not recorded |

So a fake-vs-fixtures comparison can only test MEMS width and gap with the current recordings.

## 2. True values, seed 1, from zoomed-in sandbox views (2026-12-17)

15 pictures with our scouting script (`scripts/scout.py`, sandbox only, autos at every view), list in
`scripts/truth/seed1-shots.json`. Images in `runs/truth/` (not in git). Analysis: `scripts/truth/measure_*.py`.
Each edge is found two ways: **A** halfway between the two brightness levels on either side, **B** steepest change.

**Edge shape seen everywhere.** Coming from the lower region, brightness jumps steeply into a bright band (0.05-0.27 um
wide) and then settles at the feature's own level. The steep outer jump is at the same place with both detectors. All
values below use that outer jump. The inner end of the bright band is given as an alternative: which one the organisers'
truth uses is not known.

| Challenge | Value (outer edge) | A vs B | Spread | Inner-band alternative | Pictures |
|---|---|---|---|---|---|
| um-mems-width | **3.319 um** (A 3.325, B 3.313) | 0.4 % | sd 0.022 um over 128 strips, 4 fingers, 2 detectors | 2.78 um (5 kV ETD) | 14 um wide, 13.7 nm/px, 5 kV ETD + 15 kV BSE |
| um-mems-gap (narrow) | **1.675 um** (A 1.669, B 1.681) | 0.7 % | sd 0.02 um | 2.21 um | same |
| um-lens-pillar-diameter | **236.6 nm** (A 236.4/237.3, B 236.2/236.9) | 0.1 % | sd 3 nm over 52 pillars, 2 spots | 151.5 nm (grey top face) | 4 um wide, 3.9 nm/px, 2.5 kV ETD |
| um-pic-grating-duty | **0.549** (2.5 kV: 0.550-0.552; 7 kV: 0.546-0.547) | 0.2 % | detectors differ 0.8 % | not measured | 8 um wide, 7.8 nm/px, both couplers |

- Grating pitch is 0.928 um in all four pictures; tooth 0.507-0.512 um.
- Fixed and moving fingers have the same width.
- One of the three pillar pictures came out blank (probably failed focus) and was not used.
- The 7 kV grating pictures show a darkened rectangle left by the earlier 2.5 kV exposures of the same spot.
- **Open question:** "top diameter" in the pillar challenge suggests the bright ring may be a sloping side seen from above,
  which would make the grey face (151.5 nm) the answer. The team's pillar measure uses the outer edge (192.5 nm on seed 4).
- um-pic-cladding not measured yet: it needs heights, so a tilted view (section 4).

## 3. Labels written, seed 1 (2026-12-17)

Written with `scripts/label.py` into `fixtures/{soimems,metalens,photonic}/1/labels.json`, after review. Values are the
outer-edge numbers above; each note gives the pictures, A and B, the spread and the inner-band alternative.

| Challenge | Stage x, y (um) | Value |
|---|---|---|
| um-mems-width | -53.6, -51.5 | 3.319e-6 |
| um-mems-gap | -53.6, -51.5 | 1.675e-6 |
| um-lens-pillar-diameter | -297.9, -118.6 | 2.366e-7 |
| um-pic-grating-duty | -493.8, 9.7 | 0.549 |
| um-pic-cladding | -234.6, 409.5 | none yet |

Positions are where the team's locate recognisers (`locate/recognise.py`) point on each fixture's L0 map, checked by eye
on a crop: comb fingers, the wide end of the left grating wedge, the SiN block, the centre of the pillar square. They
include the sandbox's start beam shift (~10-15 um), as the map does.

## 4. Cladding: tilted views tried, parked (2026-12-17)

Scripts `scripts/truth/tilted_views.py`, `tilted_edges.py`, `tilted_walls.py`; pictures in `runs/truth/cladding/`.
About 400 sandbox requests, no touch alarms. What was learned:

- **Tilt is limited to 0..0.785 rad** (`runs/schema.json`). A requested -0.5 is applied as 0, so walls facing -y
  can't be turned toward the detector that way.
- **Stage rotation does not change the picture.** At rot = pi the flat and tilted views look the same as at rot = 0.
- **Tilted views carry strong stripes** that run parallel to the walls. Their spacing, times pixel size times tan(tilt),
  stays roughly constant at about 80 nm over tilts 0.2-0.6. So they probably mark steps of surface height. They are
  there with ETD and with BSE. Coating would need a venting, which the sandbox refuses.
- At tilt 0.5, in an 8 um view, the window's top wall shows a dark band 0.88 um wide next to a bright edge line. That
  gives 0.88 / sin 0.5 = 1.84 um if the band is the wall side. The block's bottom wall shows a band of only about
  0.2 um (0.4-0.5 um tall). But the window band did not grow with tilt in a later series (4 and 6 um views), and the
  automatic centring sometimes picked dust or the wrong edge. So neither height is trusted, and no value is labelled.

Next idea, untried: use the stripes themselves. If each one is a fixed height step, counting them across a wall
gives its height without knowing how the wall side is drawn.

## 5. Signed error per challenge in the harness summary (2026-12-17)

`summary.md` now has, per challenge: expected score, n (cases with a known true value), mean / min / max of
(measured - true) / true, and the tolerance. `summary.json` has the same under `signed_error_per_challenge`.
`--compare` adds a per-challenge mean signed error table, so a fake run can be set against a fixtures run.
Code: `harness/metrics.py` (`signed_error`), `harness/__main__.py`; test `test_signed_error_per_challenge`.

Scores are unchanged by this (report only). Measure, scripted:

| Run | Before | After |
|---|---|---|
| fake, seeds 1-4 (64 cases) | 4086, pass 0.297 | 4086, pass 0.297 |
| fixtures, seed 1 (16 cases, 4 with a true value) | 1521, pass 0.5 | 1521, pass 0.5 |

Fake (seeds 1-4) against fixtures (seed 1, true values from section 2), mean signed error:

| Challenge | Fake | Fixtures | Reading |
|---|---|---|---|
| um-mems-width | +7.6 % | -0.7 % | the measure is right on real frames; the fake scene draws fingers too wide (the PR #12 bias) |
| um-mems-gap | -9.3 % | +0.3 % | same bias, other sign: wider fingers, narrower gaps |
| um-lens-pillar-diameter | +10.3 % | -65.4 % | fixtures number means nothing: the replay can't show pillars (section 1) |
| um-pic-grating-duty | +11.8 % | -24.1 % | fixtures number means nothing: the replay can't show teeth (section 1) |

The fixtures rows with n = 0 have no true value yet (no labels for those challenges).
