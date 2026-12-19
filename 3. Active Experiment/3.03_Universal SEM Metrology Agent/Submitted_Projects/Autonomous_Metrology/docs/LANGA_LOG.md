# Langa's build log: align, locate and measure

What changed, why, how it was checked, and what is still unproven. Newest entry at the bottom.
Add an entry for each piece of work. If it edits something from an earlier entry, list that under "Changes to
earlier work" and leave a pointer in the old entry.

**The big picture:** align gives a bright, steady, sharp image; locate finds the target; measure reads the
number; the orchestrator submits it. Each of the 16 challenges allows one attempt, and time lowers the score.

## Status

| Piece | State |
|---|---|
| Align: gun, aperture, stigmator centre | **Works live on all 4 specimens**: 32 of 32 runs at full beam (seeds 3 and 4) |
| Align: astigmatism | `stigY` corrected for MEMS width and gap (entry 8). `stigX` not corrected |
| Locate: finding the target | **15 of 16 live on seed 4**. The miss (MEMS pitch) was fixed and then found live |
| Focus (end of locate) | Within 77 um of `autoFocus` on 13 of 16 (seed 4). M2, M3 and spiral are 180 to 780 um away, but look sharp. Close up, up to 110 um off, so lens and grating focus again (entry 9) |
| Locate: fine centring on one finger / track / pillar | Not built |
| Measure: MEMS pitch, width, gap | **Built and run live on seeds 2, 3, 4** (entry 8). Exact edge position for width and gap unconfirmed |
| Measure: lens period, grating pitch | **Full practice runs work live on seeds 2 and 4** (entry 9) |
| Measure: the other 11 | Still the starter code |

Unscored sandbox only, no scored attempts used. Entries 1 to 6 are in `main` (Brendan merged them on 2026-12-16, pull request #6).
Entry 7 is on `langa-branch`, not in `main` yet. Entries 8 and 9 are there too.

## Where to find the proof

**Teammates:** the run scripts, `trace.jsonl` and `console.txt` files are in main, in
`docs/evidence/langa-sandbox-runs/` (read `runs/` below as that folder). The images and frames (43 MB) are kept out of
main so every clone stays small. For those, get the full zip from the `langa-branch` branch:
`git show 12a7975:docs/evidence/langa-sandbox-runs.zip > langa-sandbox-runs.zip`, then unzip it into `runs/`, and every
path below works. (Git ignores `runs/` itself.)
All of these are unscored sandbox runs.

| Run folder | What it proves | Entry |
|---|---|---|
| `runs/live-asic-2-133332` | Nothing works yet: the server dropped out and align crashed. No `images/` folder | 3 |
| `runs/live-asic-2-134102` | The "before": gun fixed, but meters frozen, focus 1.2 mm off, M1 to M4 missed | 3 |
| `runs/live-asic-2-144723` | The "after" on ASIC: meters, focus, pad and M1 to M4 | 5 |
| `runs/live-soimems-2-152031` | Align works on MEMS; locate lost to a server outage | 6 |
| `runs/live-soimems-2-154150` | Align, locate and focus work on MEMS; also holds the focus and astigmatism test images | 6 |
| `runs/live-photonic-2-...`, `runs/live-metalens-2-...` | First runs on these two specimens (not in the zip) | 7 |
| `runs/live-all16-s3-...` | All 16 start states, before most fixes: 13 of 16 found (not in the zip) | 7 |
| `runs/live-all16-s4-...` | All 16 start states, after the fixes: 15 of 16 found (not in the zip) | 7 |
| `runs/live-comb-s4-...`, `-s3-...`, `-s2-...` | Pitch works live; width and gap fail (the "before") | 8 |
| `runs/live-dose-...` | Finger width against number of images, at 2.5, 5 and 15 kV | 8 |
| `runs/live-fresh-s4-...`, `-s3-...`, `-s2-...` | Width and gap with focusing on a neighbouring spot (the "after") | 8 |
| `runs/live-lattice-...` (four folders) | Lens and grating close-ups at several zooms, our focus against the sandbox autos | 9 |
| `runs/20261216-1307...` to `-1314...` | Full practice runs of lens period and grating pitch | 9 |
| `runs/live-charge-...` | Which setting stops surface charging (not in the zip) | 7 |

**Inside each folder**
- `console.txt` (last three folders only; the first two runs' printouts were not kept): the printed results. Lines starting `COLUMN`, `FOCUS` and `STIG` give our settings minus the sandbox's
  auto settings (close to 0 is good; astigmatism is not, because it is not built). Ignore the `FOCUS -423` in
  `live-soimems-2-152031`: locate never finished there, so our autofocus had not run.
- `trace.jsonl`: every action, with its time and reason. `frames/`: the images taken along the way.
- `images/`: the pictures worth looking at.

**Pictures to open first**

| Picture | Shows |
|---|---|
| `live-asic-2-134102/images/4_pad_ourfocus.png` | Bond pad as the old autofocus left it: blurred |
| `live-asic-2-144723/images/2_after_locate.png` | Bond pad as our code leaves it now: sharp |
| `live-asic-2-144723/images/map_preview.png` | ASIC map with the pad and M1 to M4 circled |
| `live-asic-2-144723/images/6_m1.png` | Close-up of the M1 band: horizontal tracks |
| `live-soimems-2-154150/images/map_preview.png` | MEMS map with the comb circled |
| `live-soimems-2-154150/images/2_after_locate.png` | Comb fingers as our code leaves them |
| `live-soimems-2-154150/images/5_um-mems-width.png` | Close-up: the centre is in the gap between two fingers |

**MEMS test images** (`live-soimems-2-154150/images/`, exact settings in `index.jsonl`). These 32 images are **not in the
zip**, to keep it small. They are on Langa's laptop; ask if you need them.
- `7_stig-true_...`: astigmatism set by the auto procedure. `7_stig-start_...`: uncorrected.
- `r0` / `r90`: scan rotation. `df-060`: focus 60 um below the auto focus.
- `8_dsx+0.3_...`: astigmatism knob moved by 0.3 on purpose.

**Checks anyone can repeat without the sandbox**
- `uv run pytest` (124 tests pass). Four real sandbox images used by the tests are in `tests/data/`.
- `uv run python -m microscopy.harness --module all --seeds 1 2 3`. Results land in `runs/harness-...`.

The scripts that made the live runs are in `docs/evidence/langa-sandbox-runs/live-scripts/` (also `runs/live-scripts/` in the zip). `collect.py` is the current one.

## Which files changed

| File | What it does now | Entries |
|---|---|---|
| `src/microscopy/align/__init__.py` | Runs the align steps in order. No longer focuses | 1, 4 |
| `src/microscopy/align/startup.py` | Checks vacuum and beam. Now survives outages | 6 |
| `src/microscopy/align/column.py` | Sets the 8 gun, aperture and stigmator-centre knobs | 1, 3, 6 |
| `src/microscopy/align/focus.py` | Autofocus, rewritten so noise no longer fools it; `autostig` corrects `stigY` | 4, 6, 7, 8 |
| `src/microscopy/locate/__init__.py` | Set the beam, map, recognise, move there, then focus | 2, 4, 6, 7 |
| `src/microscopy/locate/overview.py` | Takes 2 images and joins them into the stage map | 2, 6 |
| `src/microscopy/locate/recognise.py` | 8 shape recognisers, one per kind of target | 2, 3, 4, 7 |
| `src/microscopy/locate/search.py` | The old search, kept for comparison only | 2 |
| `src/microscopy/outage.py` | New: repeats a step when the server drops out | 6 |
| `src/microscopy/config.py` | The tunable numbers for all of the above | 1 to 8 |
| `src/microscopy/measure/__init__.py` | Picks the measuring method per challenge, focuses, measures | 8, 9 |
| `src/microscopy/measure/comb.py` | New: MEMS pitch, width and gap from finger edges | 8 |
| `src/microscopy/measure/periodic.py` | New: repeat spacing of pillars and grating teeth | 9 |
| `src/microscopy/harness/truth.py` | Test helper: clears the beam shift before going to a target | 9 |
| `tests/test_measure_comb.py`, `tests/test_measure_periodic.py` | New tests for measuring | 8, 9 |
| `tests/test_align_column.py`, `tests/test_locate_recognise.py` | Tests for column and locate | 1 to 7 |
| `tests/test_align_focus.py`, `tests/test_outage.py`, `tests/data/` | New tests and their real images | 4, 6, 7, 8 |
| `tests/conftest.py` | The team's test stub gained `state()` | 1 |

To see the exact lines: `git show 6b0d233` for entries 1 to 3, `git diff 6b0d233 langa-branch -- src tests` for everything since.

---

## 1. Align: column alignment (2026-12-15)

> Changed later: outage recovery, probe logging and the frozen-meter fix (entry 3); align no longer focuses (entry 4).

**Why.** Challenges start with about 4 % of the beam reaching the sample. The image is mostly noise, so focus,
locate and measure cannot work until this is fixed.

**What changed**
- `src/microscopy/align/column.py`: replaced the stub.
  - `align_gun`: nudges each of the 4 gun knobs both ways, fits a parabola to the log of the beam current, and
    jumps to the peak.
  - `align_to_zero`: the aperture and stigmator-centre meters give a distance but no direction. Four readings
    pin down the zero point, like GPS.
  - `align_column`: runs gun, aperture, stigmator centre. Same name and output as before.
- `src/microscopy/config.py`: step sizes and "good enough" limits.
- `tests/conftest.py`: the test stub was missing `state()`, which the interface requires.

**How it was checked.** `tests/test_align_column.py` (14 cases) and the harness (16 challenges x 3 seeds, fake):

| | Before | After |
|---|---|---|
| Beam current | 4.7 % | 100 % |
| Aperture wobble | 10 px | 0.13 px |
| Focus error | 0.48 mm | 0.35 mm |
| Writes, whole align stage | 20 | 40 |

**Not proven.** The simulator uses the same curve shapes this code assumes, so it was likely to do well there.

**Learned.** The sharpness score counts noise as detail: grainy images scored *higher* than clean ones. That is
a big part of why autofocus is unreliable, and the first thing to fix next.

---

## 2. Locate: stage map and shape recognisers (2026-12-15)

> Changed later: `solve` also focuses, and the metal window recogniser was fixed (entry 4).

**Why.** The baseline photographed 12 tiles and drove to whichever spot had the most texture: essentially random,
0.55 mm off on average.

**What changed**
- `src/microscopy/locate/overview.py` (new): maps the whole stage in 2 frames at 100x instead of 12 tiles at 300x.
  It also resets the beam shift; challenges start with about 10 um in each axis, which offsets every position.
- `src/microscopy/locate/recognise.py` (new): finds each target by shape and size. No saved coordinates, because
  the scored specimens may be laid out differently. 8 recognisers cover the 16 challenges:

| Recogniser | Looks for | Challenges |
|---|---|---|
| `bond_pad` | solid bright square | asic-pad |
| `metal_window` | largest bright block, split into 4 equal bands | asic-m1 to m4 |
| `comb` | densest patch of horizontal lines | mems-width, pitch, gap, tilt-height |
| `heater` | densest patch of vertical lines (the spiral is under it) | pic-spiral-pitch |
| `grating` | wide end of a long wedge | pic-grating-pitch, duty |
| `cladding` | small solid rectangle, wider than tall | pic-cladding |
| `lens` | largest bright block | lens-diameter |
| `test_field` | solid square beside the lens | lens-period, pillar-diameter |

- `src/microscopy/locate/__init__.py`: `solve` now maps, recognises and drives there. If nothing matches, it goes
  to the busiest spot and says in `why` that this is a guess.
- `src/microscopy/locate/search.py`: the old search, kept for comparison only.

**How it was checked.** `tests/test_locate_recognise.py` (35 cases), mostly on the real recordings in
`fixtures/mini`. The target must land inside the view that measure uses.
- 16/16 recognised. The worst case uses about half of the allowed error.
- Still 16/16 with each challenge's starting contrast, brightness and dwell; with 0.2 mm defocus; with weak beam.
- The answer follows when the whole map is shifted, so it is not memorised.
- An empty map finds nothing. This test caught two bugs: noise passing as a comb, and noise passing as a lens.

| Harness (fake, 48 cases) | Before | After |
|---|---|---|
| Position error | 0.55 mm | 0.48 mm |
| Writes | 14 | 3 |
| Expected total score, full pipeline | 0 | 1039 of 16000 |

**Why the harness barely improves.** The simulator draws each target alone on an empty background, at the wrong
size, so only the bond pad is recognised there. The real recordings look completely different. Don't read much
into 1039 either: it is 4 passes out of 48.

**Not proven**
- One recorded seed only. The size limits come from it.
- The expected positions in the tests were read off the maps by eye. They are not ground truth.
- M1 to M4 as four equal bands is an assumption.
- 100x magnification has not been tried on the real server.
- It centres the *region*, not one finger or track. A band centre can fall on a gap between tracks.

---

## 3. First sandbox runs and what they broke (2026-12-15, ASIC seed 2)

**Why.** The simulator shares our assumptions, so only the real microscope can test them.

**Run 1** (`runs/live-asic-2-133332`): the server went busy during the gun step and align crashed. No result.
Fixed in `column.py`:
- Outages: align goes back to the best setting found and starts a new round. If the server stays down, it still raises.
- Every probe is logged with its knobs and meter reading.

**Run 2** (`runs/live-asic-2-134102`): finished in 16 minutes, much of it waiting for a busy server.

| Check | Result |
|---|---|
| Gun | 20 % -> 100 % in one round; knobs equal `autoSource` to 4 decimals |
| Outage during the gun step | Recovered |
| Aperture | Not moved. Off by 0.30 / 0.15 knob units against `autoLens` |
| Stigmator centre | Not moved. Off by 0.08 / 0.23 against `autoStigCentre` |
| Focus | We chose 10.18 mm, `autoFocus` 8.96 mm. The start value was 9.49 mm |
| Stage map | Clear, although badly out of focus |
| Bond pad | Found; the close-up shows it whole, about 9 um off centre |
| M1 to M4 window | Clearly visible on the map, but not recognised |

**Frozen meters.** Wobble read 12.5 px at all 10 settings tried, then 7.2 px after an image at the starting setting.
The panel texts seem to refresh only when the microscope's clock moves, and setting a knob does not move it.
- Fix: `settled_readouts` waits one frame before reading. Waits are not writes; it adds 5 requests per run.
- Guard: if a meter never responds, stop after one round and log `meter_frozen`.
- The gun does not need this: `gunTransmission` updates at once.
- Checked offline: a simulated frozen panel fails without the wait and passes with it. The 48 fake cases end on
  identical knobs. **Still needs a live check:** the outage may have played a part in the freeze.

**Why focus failed.** The start view holds nothing but noise and bright charging streaks, and the sharpness score
rewarded those. Focusing after locate, on a bright feature such as a pad, should help.

**Why the window was missed.** It is dimmer than the pads: 24 % of the way from background to brightest, and the
cutoff is 35 %.

**Also learned**
- Seed 2 has 8 pads per row, seed 1 has 9, and the alignment marks moved. Shapes generalise; saved positions would not.
- The correct column knobs differ between seed 1 and seed 2, so they cannot be hard-coded.
- For Varrun and Brendan: control values read right after `autoFocus` can be stale until the clock moves. My script
  first reported a focus error of 0 because of this. `harness/truth.py` reads them the same way on live runs, and the
  seed 1 fixtures store the start focus as `truth_controls.focus`.

---

## 4. Metal window and autofocus (2026-12-15)

> Confirmed live in entry 5.

**Why.** Both failed in the first sandbox run (entry 3).

### Metal window (M1 to M4)
- `locate/recognise.py`: large blocks now use a lower brightness cutoff (15 % instead of 35 %). On the live map the
  window sits at 24 %, because the pads outshine it.
- Side effect found and fixed: the lower cutoff also caught the window's faint outline and shifted the M4 centre by
  14 um. The width now comes only from columns that are mostly bright.

| M1 to M4 band centres | Before | After |
|---|---|---|
| Live map, seed 2 | not found | within 2.0 um |
| Recorded map, seed 1 | within 2.3 um | within 2.5 um |

### Autofocus
- `align/focus.py`, new score: splits the image into two sets of scan lines and counts only edges present in both.
  Noise differs between them and cancels. It uses left-right slopes only, so charging streaks don't count.

| Real image (ASIC seed 2) | Old score | New score, signal / noise |
|---|---|---|
| Pad, sharp | 0.056 | 29 |
| Pad, 1.2 mm out of focus | 0.012 | 4 |
| Empty static | 0.115 | about 0 |
| Empty with streaks | 0.182 | about 1 |

- New search: 5 coarse images, then 2 rounds of 3, calculating the peak from a parabola. 11 images instead of 18.
- If nothing in view has edges, it leaves the focus alone instead of guessing.

**How it was checked.** 121 tests pass, 8 of them new. Real sandbox images are in `tests/data/`. From 0.2 to 0.6 mm out
of focus, it ends within 24 um on all 16 targets of the recorded maps.

### Changes to earlier work
- `align.solve` no longer focuses. The start view is usually empty, and the live stage map was readable even 1.2 mm
  out of focus. Skipping it would have saved about 94 s in the live run.
- `locate.solve` now zooms to a 120 um view of the target and focuses there: 15 writes instead of 3. Measure never
  focuses by itself, so it inherits this focus.
- `align.autofocus` keeps its name and its `span`, `steps` and `refine` arguments. The defaults changed, the unused
  `metric` argument and the `sweep` helper are gone, and it returns the new score (0 = nothing to focus on).
- The write-count check in `tests/test_locate_recognise.py` went from 3 to 15.

| Harness (fake, 48 cases) | Entry 3 | Now |
|---|---|---|
| Align writes / estimated time | 40 / 21 s | 20 / 13 s |
| Locate writes / estimated time | 3 / 1.3 s | 15 / 7.3 s |
| Full pipeline writes | 44 | 36 |
| Expected total score | 1039 | 1320 (5 of 48 cases pass, so still mostly luck) |

**Not proven or known limits**
- Not tried live yet.
- Uncorrected astigmatism pulls the focus off, by about 30 to 60 um in the simulator.
- 25 um is enough to see a pad, not for the smallest targets: at an 8 um view, depth of field is only about 1 um. They need
  a second, finer focus at measuring magnification.
- The simulator's tiny lens test field (10 um) has too little detail to focus on, so focus stays put there.

**Teammates affected**
- Ahadu: the target is now focused when measure starts. Refocus with a small `span` after zooming in.
- Brendan: in agent mode, `align` no longer focuses; `locate` does. Nothing in the agent code changed.

---

## 5. Sandbox rerun: the fixes hold (2026-12-15, ASIC seed 2)

**Why.** To check the changes from entries 3 and 4 on the real microscope.
Proof: `runs/live-asic-2-144723` (`console.txt` for the numbers, `images/` for the pictures).
No code changed in this entry.

| Check | Run 2 (entry 3) | This run |
|---|---|---|
| Gun | 20 % -> 100 % | 20 % -> 100 % |
| Wobble | stuck at 12.5 px | 7.2 -> **0.2 px** |
| Stigmator shift | stuck at 0.3 px | 1.7 -> **0.0 px** |
| Aperture / stigmator-centre knobs, difference from the auto procedures | up to 0.30 | **0.02 or less** |
| Focus, difference from `autoFocus` | 1217 um | **17 to 21 um** |
| Bond pad | found, blurred | found, sharp, about 7 um off centre |
| M1 to M4 window | missed | **all four bands found** |
| Align time / writes | 323 s / 50 | 70 s / 17 |
| Locate time / writes | 190 s / 5 | 87 s / 15 |

Both runs include server stalls, so the times are rough. Align plus locate took 157 s, which alone would cost about 27 % of
a score.

**Frozen meter confirmed.** With a one-frame wait, every probe gave a different reading.

**Not confirmed.** The run ended early: a request timed out after the M1 close-up. M2 to M4 fall in the right bands on
the map but have no close-ups. This is one specimen and one seed.

**Found**
- A timed-out request (`httpx.ReadTimeout`) is not retried: the client and `column.py` only handle 429 and 503. In a
  scored run it would end the stage. Not fixed yet.
- Astigmatism is off by 0.31 / 0.12 (`stigX` / `stigY`) and nothing corrects it. Fine detail on the pad is visibly smeared.
- For Ahadu: in the M1 band of this chip the tracks run **horizontally**, many thin ones stacked up.
- Our focus score cannot see horizontal lines, so a close-up of only M1 tracks would give it nothing to focus on.

---

## 6. Outage recovery and first MEMS runs (2026-12-15, MEMS seed 2)

**Why.** In the first MEMS run (`runs/live-soimems-2-152031`) the server kept dropping out. Align stopped with an error
once and locate never finished.

**What changed**
- New `outage.py`: `keep_trying` repeats a whole step (set the knobs and read the result) for up to 4 minutes when the
  server is busy or a request gets no reply. Real errors still stop at once. It must never wrap `submit`.
- `config.py`: `OUTAGE_PATIENCE_S` and `OUTAGE_PAUSE_S`.

**Changes to earlier work**
- `align/column.py`: the recovery code from entry 3 (`_server_busy`, `recover`) is replaced by `keep_trying`, which also
  covers the reads it missed.
- `align/startup.py`, `align/focus.py`, `locate/overview.py` and `locate/__init__.py` now use it too.
- `tests/test_align_column.py`: the "server stays down" test uses a short patience so it runs quickly.

**How it was checked.** 124 tests pass, 3 of them new; one runs align and locate on a fake server that fails every 7th
call. 48 fake cases end on the same knobs as before. Then live, `runs/live-soimems-2-154150`:

| Check | Result |
|---|---|
| Gun / wobble / stigmator shift | 100 % / 0.1 px / 0.0 px |
| Column knobs, difference from the auto procedures | 0.01 or less |
| Focus, difference from `autoFocus` | 18 um (start was about 450 um off) |
| Comb | found; the view centre is in the gap between two fingers |
| Align / locate writes | 24 / 15, including repeats |

Recovery worked for 5 lost requests. Align still gave up once after 4 minutes without a reply, and only finished because
the test script started it again.

**Not proven.** One MEMS seed. Positions are checked by eye.

**Learned**
- Each lost request costs about 60 s here (120 s with the normal client setting), so a shorter timeout matters more than
  more patience.
- With the fingers horizontal, the focus score is only noise (about 4 or less). With the scan rotated 90 degrees the same
  fingers score 42 to 55, so rotating the scan solves the horizontal-line problem.
- Astigmatism is off by 0.29 / 0.19 and shifts the best focus on these fingers by roughly 40 um.
- The full `fixtures` recordings are not available: the repo has no such release tag and nobody on the team has them. The
  40 images saved in this run replace them.

**Photonic (seed 2): not run.** It was stopped while still connecting so that the laptop could be closed. No results.

---

## 7. All 16 start states, live (2026-12-16, seeds 2, 3 and 4)

*Edited later: entry 8 changed the MEMS voltage in `LOCATE_BEAM`.*

**Why.** Photonic and metalens had never run live, and each challenge starts with its own voltage and detector, which
changes how the map looks. Built on top of `main`, then copied to `langa-branch`.

**What broke, and the fix**

| Problem seen live | Cause | Fix |
|---|---|---|
| Grating and cladding not found | Pads outshone them, so they fell under the brightness cutoff | Try cutoffs 35, 25, then 15 % |
| M2 and M3 missed | The standard detector makes the chip outline glow, and it won as "largest block" | Remove thin outlines first |
| Lens centre 35 um off | Noise merged with the lens | Smooth more; cutoff must clear the noise |
| Focus 465 um off (photonic) | Charge changed the image during the search | Find the peak from all readings, not only the last round |
| Grating view turned pure white | Charge builds up with every image | Locate at 1.5 kV on photonic and metalens |
| MEMS gap missed | Backscatter detector makes the pads outshine the comb | Always use the standard detector on MEMS |
| MEMS pitch missed | A folded spring has lines too | Lines must fill the upper, middle and lower third |

**Charging test** (8 images of the same spot)

| Setting | Photonic grating | Metalens test field |
|---|---|---|
| Start settings | 100 % of pixels maxed out | brightness 61 -> 78 % |
| Low vacuum | stable, but streaky | stable, but noisy |
| 2.5 kV | 42 -> 55 % | 40 -> 47 % |
| **1.5 kV (used)** | **32 -> 32 %** | **38 -> 38 %** |

**Results, all 16 challenges**

| | Seed 3 (before most fixes) | Seed 4 (after) |
|---|---|---|
| Full beam | 16 | 16 |
| Right target (checked by eye on the map) | 13 | 15 |
| Align + locate time | 32 to 58 s | 47 to 98 s |

**First full practice run** (`runs/20261216-115115-um-mems-pitch`, seed 4, dry run): align, locate and measure ran by
themselves in 125 s and found the comb. Measure, still the starter code, gave 13.42 um; Varrun's fit for this chip is
13.48 um (0.5 % off, 1 % allowed). Partly luck: the spacings within that image varied by 16 %.

**Changes to earlier work**
- `locate/recognise.py`: `_largest_block` rewritten; `_solid_rectangles`, `grating` and `_line_patch` changed as above.
- `locate/__init__.py`: one extra write for the beam settings (`LOCATE_BEAM` in `config.py`). The spiral is left out,
  because it is buried and a weak beam would not reach it.
- `align/focus.py`: `_peak` uses every reading. `FOCUS_MIN_SIGNIFICANCE` went from 5 to 4.
- `tests/test_locate_recognise.py`: write limit 15 -> 16, plus the 7 live maps that used to fail (`tests/data/maps/`).

**Not proven**
- Spiral, M2 and M3 focus disagree with `autoFocus`. The images look sharp, so `autoFocus` may be the one that is wrong
  (charging, very fine lines). Not settled.
- Positions are checked by eye, not against labels.

**For whoever works on measure**
- On photonic and metalens the voltage is 1.5 kV and the detector is `etd` when measure starts.
- M1 and M3 tracks run sideways, M2 and M4 up and down.
- MEMS pitch from matching edges gives 19.96 um on seed 2, the same as Varrun's independent fit. The starter code gives
  28.4 um or 11.5 um.

**Correction.** On 2026-12-15 a test merge with `main` ran in a temporary copy, without Langa's OK. It never touched a
branch or GitHub, and has been deleted.

---

## 8. Measure: MEMS pitch, width and gap (2026-12-16, seeds 2, 3 and 4)

**What was built**
- `measure/comb.py`: scan turned 90 degrees so fingers stand upright, then the thin bright line on every finger edge is
  found. Every fourth line is the same edge of the next moving finger: that is the pitch. Fingers are the evenly wide
  intervals, gaps the uneven ones. Brightness is not used to tell them apart, because fingers can turn darker than gaps.
- `measure/__init__.py`: the three MEMS challenges use it. For width and gap it focuses 35 um along the comb, then comes
  back and measures one image of the untouched spot. If it can't measure, the starter code still gives an answer.
- `align/focus.py`: new `autostig`, which corrects `stigY`.
- `tests/test_measure_comb.py` (new) and one new test in `tests/test_align_focus.py`.

**Why focus beside the target.** In the first live runs the fingers looked wider after many images of one spot (seed 4:
3.3 to 4.0 um). On fresh spots at 2.5 kV, six images changed nothing (3.128 to 3.129 um). At 15 kV they grew from 3.11 to
3.57 um. The physical cause was not established.

**Live results (um).** "Autos" is our own measurement on a fresh spot after the sandbox's auto focus and stigmation.

| Seed | Pitch, ours | Pitch, Varrun | Width, ours | Width, autos | Gap, ours | Gap, autos |
|---|---|---|---|---|---|---|
| 4 | 13.476 | 13.48 | 3.107 | 3.129, 3.115 | 2.554 | 2.556, 2.566 |
| 3 | 14.487 | 14.48 | 4.306 | 4.315, 4.304 | 1.631 | 1.627, 1.636 |
| 2 | 19.949 | 19.96 | 3.441 | 3.414, 3.401 | 2.297 | 2.326, not measured |

The pitch column is from the first version of `comb.py`. Full practice runs with the final version gave 13.477 um on seed 4
(70 s) and 14.479 um on seed 3 (73 s): `runs/20261216-123904-um-mems-pitch` and `runs/20261216-124017-um-mems-pitch`.

**Still unproven**
- Width and gap are repeatable, but both columns use the same edge rule. If the organisers define the edge elsewhere on the
  bright line, both are wrong together. Line centre instead of outer side would make width about 6 % smaller on seed 4.
  Varrun's widths move in steps of about 0.24 um, too coarse to settle it.
- The simulator can't check width or gap: it draws fingers about 10 % wider than the true value it reports.
- Width and gap take 101 to 118 s for the whole run, against 58 to 73 s for pitch.

**Offline score, measure alone (seeds 1 to 3):** 2265 before, 2639 after.

**Changes to earlier work**
- Entry 7, `config.LOCATE_BEAM`: MEMS now uses 2.5 kV for locate and measure, instead of each challenge's own voltage. This
  also affects MEMS height, where locate has not been rerun live with it.
- Entry 4, `align/focus.py`: `autostig` added. `autofocus` itself is unchanged.

---

## 9. Measure: lens period and grating pitch (2026-12-16, seeds 2 and 4)

**What was built**
- `measure/periodic.py`: splits the averaged line profile into waves and finds the repeat spacing. On the grating the
  strongest wave is an overtone, at a third of the true spacing, so it looks for the longest spacing whose whole family of
  overtones is visible.
- `measure/__init__.py`: both challenges zoom to 15 um, focus and stigmate again (20 images), then measure one image.
- `tests/test_measure_periodic.py` (new).

**Why focus again.** Locate focuses on a 120 um view. That left it up to 110 um off, and the grating was invisible close up.

**Live results (um).** "Autos" is our own measurement after the sandbox's auto focus and stigmation.

| Challenge | Seed | Full practice run | Autos | Difference | Time |
|---|---|---|---|---|---|
| Lens period (1.5 % allowed) | 2 | 0.4497 | 0.4491 | 0.13 % | 113 s |
| Lens period | 4 | 0.4684 | 0.4690 | 0.13 % | 154 s |
| Grating pitch (1 % allowed) | 2 | 0.8693 | 0.8681 | 0.14 % | 130 s |
| Grating pitch | 4 | 1.0279 | 1.0280 | 0.01 % | 123 s |

**Still unproven:** there is no independent reference for these two on the live chips, only agreement with ourselves across
zooms and focus settings. On the simulator, where the truth is known, all six cases are within 0.03 % when in focus.

**Offline score, measure alone (seeds 1 to 3, both with the corrected test helper below):** 2970 with the starter code, 4304
now.

**Slow part:** the second focusing takes 20 of the run's 37 images.

**Changes to earlier work**
- `harness/truth.py` (Brendan's): `go_to_target` now also clears the beam shift, as locate does. Before, small targets were
  out of view in the measure-only benchmark, so older measure-only scores are not comparable with new ones.

---

## From the official guide (read 2026-12-15)

- The general guide says challenges open in order, but our competition's menu shows them as "Ready" at the same
  time (screenshot, 2026-12-15; challenges 1 to 11 visible). So we can probably choose the order.
- The clock is wall time, but it excludes time the server spends waiting for its own engine.
- Scored specimens have no loose dust unless a challenge sets it. The sandbox has all of it, so it is harder.
- Lower scan resolution (`res`, `tvScan`) gives faster frames, which could speed up the focus search.
- The public simulator does not contain the scored specimens or seeds, so don't rely on remembered positions.
- The competition is listed as open, with no start or end date. Confirm the deadline with the organisers.

## Open questions

- Every brief says "Use one metrology algorithm across all 16 tasks". Langa decided on 2026-12-15 to carry on with
  per-target recognisers.
- Chloe: labels for the MEMS comb and the ASIC window, and a check of the M1 to M4 bands.
- Brendan / Varrun: the fake scenes don't resemble the recordings. Could the locate benchmark use fixtures?

## Next

1. Measure: spiral pitch, tracks, pad and lens diameter.
2. Centre on one feature and refocus after zooming in.
3. Full practice runs, align to measure.
4. Astigmatism for the other targets, if time allows.
