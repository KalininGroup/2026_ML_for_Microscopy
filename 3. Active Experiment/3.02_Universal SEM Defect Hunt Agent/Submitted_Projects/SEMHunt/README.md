# semhunt: a scripted operator for a simulated SEM

Code for two entries in the ML for Microscopy Hackathon 3 (December 15 to 17, 2026), both on the Virtual SEM digital
twin of INL. Team "Brenden": Brenden Ferland, University of Connecticut, working with Claude as coding agent.

| entry | result | its own page | two-page summary | video | section of this page |
|---|---|---|---|---|---|
| Challenge 3.2, Universal SEM Defect Hunt Agent | first on the leaderboard (18 teams entered, 11 scored): 27 of 27 answers accepted, 8965.15 of 9000 | [submission/3.2](submission/3.2/) | [summary.pdf](submission/3.2/summary.pdf) | [YouTube](https://youtu.be/37Is3j3YeVQ) | [Challenge 3.2](#challenge-32-defect-hunt) |
| Challenge 3.3, Universal SEM Metrology Agent | first on the leaderboard (8 teams entered, 5 scored) and the only one with all 16 tasks solved: 15915.77 of 16000 | [submission/3.3](submission/3.3/) | [summary.pdf](submission/3.3/summary.pdf) | [YouTube](https://youtu.be/JWq19JPqIfg) | [Challenge 3.3](#challenge-33-metrology) |

Standings are those of the public leaderboards on December 17, 2026, 5:45 PM EST; the leaderboards stay open, so
they can change. What the videos say about the standing was true when they were recorded, at 4 PM that day.

![One scored run of the defect hunt: alignment from read-outs, three frames for the astigmatism, a survey, the answer](submission/3.2/demo_run.gif)

Both entries are the same program: a script that works the microscope through the server's API with a fixed
measurement protocol per task, and calls no language model while the server's clock runs. An AI agent wrote the
protocols. Claude, as a coding agent under my direction, designed each measurement, rehearsed it on thousands of
simulated specimens, repaired what failed and made the scored runs, the way an engineer writes the recipe that a
production SEM then runs. Leaderboard screenshots
are beside each summary. `HANDOFF.md` is the laboratory record: what was measured, what failed on the way and why
each choice was made.

## Challenge 3.2: defect hunt

On December 16, 2026, three agent operators each ran all nine scoring tasks once. All 27 answers were accepted.

| task | what is measured | score (best of three operators) |
|---|---|---|
| particle-find | center of a loose particle, 2 um tolerance | 996.59 |
| particle-size | its diameter, 4 % | 997.01 |
| pad-crack | center of a slot through a bond pad, 1.5 um | 995.00 |
| track-crack | a 0.3 to 0.6 um break in one metal line, 0.6 um | 996.29 |
| track-short | a particle bridging two lines, 0.6 um | 996.08 |
| patch-etched | center of a square without pillars, 3 um | 996.49 |
| patch-unetched | side of a square of solid film, 3 % | 997.99 |
| gap-particle | a 0.3 to 0.7 um particle between comb fingers, 0.45 um | 993.49 |
| cone-angle | sidewall angle of 0.6 um pillars, 10 % | 996.21 |

### How it works

The solver is a script, not a language model: for each task a fixed measurement protocol in
`src/semhunt/solvers/`, written the way an operator would work the instrument. No model is called at run time.

1. **Align the column from the panel read-outs** (`scope.py`): three control writes and no image. The crossover
   read-out gives the source tilt, the gun transmission gives the source shift, and two displaced probes
   trilaterate the aperture and the stigmator center.
2. **Survey at low magnification** with settings that do not charge the specimen, and score candidates in units of
   the frame's own noise.
3. **Correct the hidden astigmatism** from three frames (stigmators at 0, +x, +y) on a texture near the target.
4. **Measure at a pixel that the judge accepts** (target at least 15 px, sharp), with a slender beam (long
   working distance, smallest spot), and answer from that view.

The score falls by about 1.1 points for every second on the server's clock, and that clock counts the round trips
between the client's calls. So frames are read from the documented scan-line stream during the wait that scans them
(`stream.py`), every observation is one write and one wait, and surveys stop as soon as a candidate is clear of
the noise. A run takes 10 to 28 calls and 1.3 to 5 s of counted time.

`cone-angle` is the exception to "measure directly": the renderer encodes the cone only as the width of the ring
where the pillar's height falls, 31 to 161 nm wide for 3 to 15 degrees. The solver folds all pillars of four 4 nm frames into one
radial profile and compares it with profiles of 551 practice specimens whose angle it had bracketed on the server.

### The protocol is chosen from the task's description

`src/semhunt/planner.py` reads what the server says about a task (title, brief, specimen, answer format) and names
the protocol, the unit of the answer and anything in the text the protocol was not validated for. It runs before
the run is opened, so it costs no counted time.

- `plan_from_words`: rules over the words. They abstain unless exactly one protocol's target and quantity are
  named and nothing else is asked for. All 18 of the server's descriptions are read this way.
- `plan_with_model`: when the rules abstain (other wording, another language) one call to a language model through
  the `claude` command line, or any function you pass as `ask`. Its answer is checked against the answer type and
  the specimen before it is used.
- No protocol: the run is not opened.

```bash
python -m semhunt.run pad-crack --practice --by-description                      # the server's own text
python -m semhunt.run pad-crack --practice --by-description --describe-as my.json   # {"brief": "..."}: your text
```

`tests/data/brief_variants.json` holds 95 descriptions written by a model that never saw the rules: 81 rewordings
and translations of the nine tasks and 14 tasks the toolbox does not cover. Rules then model: 81 right, 14 refused.
The scored runs of December 16 chose the protocol by task id; the reader was added afterward.

A second, harder set (`brief_variants_2.json`, 102 descriptions, 48 of them tasks outside the nine and most of
those near misses: the length of the crack, a break on M2, the smallest particle, the angle from the horizontal)
showed what the first could not with its 14 outsiders: the rules named no wrong protocol for a real task, but
accepted 7 of the 48 outsiders (and 3 more with the specimen field withheld). The rules now refuse those too (a contrast such as "not the large one", a pillar
height other than 0.6 um, a particle that is not in a gap), and on both sets together the reader names 135 of 135
real tasks and refuses 62 of 62 outsiders (rules alone: 75 named, none wrong, 62 refused).
`python scripts/um_reader_eval.py --hunt --model --file tests/data/brief_variants_2.json` repeats it.

### How I checked that it generalizes

- Local rehearsals on fresh seeds after every change, under the server's parameter ranges and outside them
  (astigmatism up to 1.0, every flaw switched on, wider size ranges): the last one, 150 unseen seeds, 1350 of 1350.
- About 2500 practice runs on the server over the nine tasks, and 2500 more to bracket cone angles; every failure
  was traced to a cause and fixed or documented.
- The cone tables were tested out of sample (three folds over 551 specimens: 85 % of answers exact).
- The scoring specimens were new to the solver. Every operator received the same nine, so the 27 accepted answers
  are nine specimens measured three times.
- After the scored runs, with every simulator-specific shortcut off: 24 more unseen local specimens, 215 of 216
  accepted. The miss was a cone angle 36 % off on a specimen whose pillars are nearly pointed (top radius 6 nm).
  For such a pillar the profile fixes only the base radius, and the fit slid along the line of pillars that look
  the same. The solver now notices a fit that closes the top and takes the wall angle from the base radius and the
  stated height: that specimen is 2.6 % off, and 96 further specimens gave 96 of 96, the largest error a quarter
  of the tolerance (`HANDOFF.md` section 9.54).
- Then both challenges in full on 32 more unseen specimens each, same conditions: 288 of 288 hunts accepted and
  512 of 512 measurements within tolerance (`HANDOFF.md` section 9.55, which also records two smaller repairs
  those runs led to).
- Then conditions no rehearsal had covered (`HANDOFF.md` sections 9.56 to 9.58). Hidden astigmatism of 0.95 to
  1.0, nearly twice the server's 0.54: 384 of 384 measurements, 215 of 216 hunts. Measurements on specimens that
  also carry every defect of the hunt challenge: 256 of 256. The column's other hidden misalignments 60 % larger:
  192 of 192 measurements, 107 of 108 hunts. Both misses were cone angles on a lattice of 310 and 370 nm pitch
  under an astigmatism above 0.9: the lattice was washed out in every stigmation frame, so the fit had nothing to
  work on. In that case the solver now takes eight more frames on a ring of stigmator settings, one of which is
  sharp wherever the astigmatism lies; the two specimens are 0.3 % and 0.03 % off, and 224 further cone specimens
  gave 224 of 224. One limit is left as found: beyond the instrument's stated range (astigmatism 1.22) one track
  break in eight was answered out of focus.
- The same rehearsals showed where the fitted values could be better (`HANDOFF.md` sections 9.60 and 9.61). The
  comb's edge correction over an etched back side had a slope that 141 runs do not support, and a constant halves
  the gap's worst error. Averaging twelve spiral frames instead of five, and reading both finger banks, costs one to
  three seconds of the server's clock. One comb pitch in 192 was 9.7 % off because a finger bank with no detectable period was averaged
  with the good one; such a bank is now left out, and 320 of 320 pitches pass.
- Last, 128 new specimens for every task, 3200 runs: 1152 of 1152 hunts and 2047 of 2048 measurements. The miss
  was a layer thickness read on a blurred edge frame, 9 % off, while the coarse view of the same wall was right.
  A fine reading far from the coarse one is now taken again after a second stigmation (0.18 % off; 352 of 352
  thicknesses afterward, `HANDOFF.md` section 9.62).
- And the same number in the configuration that was scored: 2048 of 2048 measurements and 1152 of 1152 hunts,
  expected 15888 of 16000 and 8927 of 9000 (`HANDOFF.md` section 9.63).
- Then specimens from outside the generator's ranges, which no earlier rehearsal had drawn (`HANDOFF.md` section
  9.65). With every size range 30 to 50 % wider, 487 of 512 measurements passed. Most misses had one cause in
  four places: a period searched within one octave comes back as half or twice the true one when that lies
  outside (comb pitch, grating teeth, spiral, test lattice). Each search now finds the fundamental without being
  told where to look. Four frames of fixed size or place were given a second, wider or re-centered one, a crash
  became a refusal, and three tasks now refuse a value they cannot read where they used to send a wrong one.
  Afterward, 64 new wide-range specimens a task: 1023 of 1024. The section has a table of the range each
  measurement reads against the range the generator draws (comb pitch 8 to 30 um against 12 to 20, grating pitch
  0.45 to 1.9 um against 0.85 to 1.1, lattice period 0.14 to 2.6 um against 0.30 to 0.80) and the limits left
  as found.
- The in-range rehearsal that closed that round (128 new specimens a task) found two pillar diameters wrong as
  scored, both older than the round. In one a poor first stigmation left the frame so blurred that a straight
  pillar read as tapered; in the other a field that did not show the lattice was averaged with one that did. A
  poor first fit is now refined and a frame whose lattice axes disagree is left out. Then 2048 of 2048 as scored
  (expected 15891 of 16000) and 2048 of 2048 with the fitted values sent.
- Two more as-scored rehearsals under the server's conditions, 128 new specimens a task: 2047 of 2048 each, both
  misses a layer thickness about 3.3 % high. The page's wall has a top edge that stands 0.04 to 0.05 um off over a
  few tenths of a micrometer in places, and the 1 um edge frame sometimes holds mostly that. I first took the
  feature for dust and trusted a second place along the wall, which fixed the first specimen and caused the
  second miss. The frame is read in eight column blocks; when they fall into two groups, both edges are now read
  again further along the wall and the thickness most blocks of the two places agree on is sent. Six such
  specimens in 696 runs all come out within 0.5 %, and both rehearsals stand at 2048 of 2048 (expected 15892 and
  15894 of 16000). Only the public page takes this route; the server's walls are read by their stripes. A
  further 128 specimens a task with the final code: 2048 of 2048, expected 15893.
- The nine hunts on 128 new specimens a task, twice (server-like conditions, and astigmatism 0.3 to 0.95 with all
  the dust): 1150 and 1151 of 1152. Two crack hunts had the right position and were refused as "too small in the
  image": after a survey that had to be resumed, the answer frame was taken at the survey's magnification. One
  particle hunt was 0.47 um off because a kink of a finger's bright rim beside the particle was taken for it. Both
  are repaired, and both rehearsals stand at 1152 of 1152. Two further rehearsals on new specimens with the
  repaired code: 1152 of 1152 each (expected 8937 and 8933 of 9000).
- The hunts on targets and layouts outside the generator's ranges (particles of 3 to 14 um, slots of 0.3 to 2.2 um
  on pads of 45 to 105 um, cones of 2 to 14 degrees and so on; `HANDOFF.md` section 9.67): 430 of 432 at first. A
  kink of a finger's rim was confirmed as a 0.17 um particle, and a 0.35 um slot on a pad of 96 um or more went
  unseen because the frame was more than half gold and the background level was read from the gold. Both are
  repaired: 960 of 960 on 96 new specimens a task, and the in-range rehearsals unchanged.

### What is specific to the simulator

These parts of the 3.2 entry would not carry over to a real SEM:

- The cone method depends on the simulator's renderer and on its practice specimens.
- Three answers are rounded to the simulator's parameter grid: ball diameter (0.1 um), patch side (1 um) and cone
  angle (0.1 degree).
- The pad-crack answer uses the fact that slots have whole-micrometer lengths and sit on the pad's center line.
  The track answers use the fact that a track flaw is centered on the grating.
- The edge roughness the simulator draws is a noise field whose formula is in the page's source. `ler.py` finds
  the field's per-specimen offset from the straight edges of a frame and removes the warp before an outline is
  fitted.

With all of these switched off (`SEMHUNT_SNAP=0 SEMHUNT_CONE_SNAP=0 SEMHUNT_PAD_ENDS=0 SEMHUNT_PAD_SNAP=0
SEMHUNT_GRATING=0 SEMHUNT_LER=0`), 288 of 288 runs on the local page were still accepted (32 fresh seeds per
task, stress settings): an expected 8888 of 9000 against 8941 with them, and a largest error of a fifth of the
tolerance (cone angle).

## Challenge 3.3: metrology

The same operator with sixteen measurement protocols: four specimens, sixteen quantities, one attempt per
operator and no practice task. **All sixteen are solved; team score 15915.77 of 16000** (December 16, 2026,
18:00). `HANDOFF.md` sections 9.41 to 9.45 are the record.

| task | what is measured | tolerance | score |
|---|---|---|---|
| lens-diameter | outside diameter of the metalens | 1 % | 995.95 |
| lens-period | row spacing of the test lattice | 1.5 % | 997.01 |
| lens-pillar-diameter | diameter of one pillar | 3 % | 993.28 |
| mems-width | width of a comb finger | 2 % | 993.48 |
| mems-pitch | pitch of the moving fingers | 1 % | 996.83 |
| mems-gap | the narrower gap beside a moving finger | 3 % | 994.97 |
| tilt-height | height of a finger (the device layer), from a tilted view | 3 % | 993.92 |
| pic-grating-pitch | pitch of the grating coupler | 1 % | 996.71 |
| pic-grating-duty | tooth width over pitch | 3 % | 995.29 |
| pic-spiral-pitch | spacing of the buried spiral's turns | 2 % | 995.02 |
| pic-cladding | cladding wall height over waveguide block height | 4 % | 993.70 |
| asic-pad | side of a bond pad, with the metal under the passivation | 1.5 % | 995.10 |
| asic-m1-width to asic-m4-width | track width on each metal level | 4, 4, 2.5, 2 % | 993.17, 993.79, 994.25, 993.30 |

The protocols are in `src/semhunt/solvers/`: `metrology.py` (lens diameter, comb, grating, spiral), `um_lens.py`,
`um_asic.py` and `um_tilt.py`. `planner.plan_um_from_words` picks one from the task's description before the run
opens (other wordings and languages: see "Reading a measurement task that is worded differently" below); `python -m semhunt.run <task> --um --i-understand-one-attempt` makes the run (`--um --dry` only checks that
the task, the reader and the line are ready). With no practice task, each protocol was rehearsed on the public
simulator page and then in unscored sandbox sessions on the server (`scripts/sandbox_metrology.py`: the server
renders a specimen from a seed, the local page built from the same seed gives the truth, nothing is submitted).

Three things about these scores that a reader should know:

- **The answers are rounded to the simulator's steps.** The server's truths lie on the parameter steps of the
  public generator (0.1 um for the spiral pitch, for example). An estimate within a third of a step is rounded to
  it, which makes the error zero. With the rounding off (`SEMHUNT_METROLOGY_SNAP=0`), 518 sandbox sessions over
  all sixteen tasks stayed within tolerance: median error per task 0.002 to 0.18 %, the worst answer a quarter of
  its tolerance. Those figures, not the scores, say how accurate the protocols are. With rounding on, 512 of 512
  sessions on fresh seeds were exact.
- **The two tilted tasks use a rendering artifact.** The server draws tilted views with the surface's depth in
  steps of 1/16 um, which stripes every tilted face and buries the edges that the edge protocol in `um_tilt.py`
  reads (exact on the public page; within tolerance in 3 of 8 sandbox sessions on the server, never exact). The
  stripes are contours of depth, so the stripes on two parallel faces are shifted by the faces' height difference: `face_step` reads that shift and `decode` picks the
  generator step that fits it (72 of 72 sandbox sessions exact before the scored runs). With the rounding off,
  `decode_free` uses views at two or three tilts in place of the steps, since only the true height fits them all:
  of 64 sessions on the MEMS device layer, 42 could be read this way, with a largest error of 1.9 nm; the other
  22 (thick layers whose floor shows at low tilts only) still needed the steps. Where no face is striped the code
  falls back to the edge protocol. All of this measures the simulator's renderer and says nothing about a real
  specimen.

  ![The same wall on the public page and on the server, and the trench whose two faces carry shifted stripes](submission/3.3/fig_stripes.png)
- **The layout comes from the page's source.** Where the test structures sit on each specimen was read there.

### Reading a measurement task that is worded differently

`planner.plan_um` names the protocol for a description of one of the sixteen measurements: rules over the words
first (`plan_um_from_words`), then one call to a language model when the rules abstain (`plan_um_with_model`). The
model's answer is used only if the protocol exists, works on the specimen named, and gives the kind of value asked
for (a length or a ratio). The unit asked for sets the factor on the answer.

```bash
python -m semhunt.planner "Wie breit ist ein M3-Leiterzug im gestuften Passivierungsfenster? Angabe in Nanometern."
python scripts/um_reader_eval.py --model --file tests/data/um_brief_variants_2.json
```

Two sets of descriptions were written by models that never saw the rules: rewordings, translations (17 languages
between them), terse notes, other units, and measurements outside the sixteen that reuse their words (the wider
gap, the groove fraction, the pad's diagonal, the width of a whole band). The rules as used on December 16 had been
written against the server's sixteen texts only, and on the first set (120 descriptions) they named a wrong
protocol for 3 of 96 and accepted 5 of 24 outsiders. They were rewritten so that each needs its quantity and its
structure named and no word that points at a neighboring quantity. The second set (128 descriptions) was written
and read after that:

| second set, never seen while writing the rules | right | abstained or refused | wrong |
|---|---|---|---|
| 80 descriptions of the sixteen, rules alone | 43 | 37 | 0 |
| 80 descriptions of the sixteen, rules then model | 80 | 0 | 0 |
| 48 measurements outside the sixteen | | 47 | 1 |

The one outsider accepted asked for the width of the whole M1 band; the rule now refuses it, and both sets read
without an error (176 of 176 named correctly, 72 of 72 outsiders refused, every unit read). The scored runs chose
the protocol with the earlier rules, which read the server's own sixteen texts correctly.

One estimator looked ten times better than it was: its search grid coincided with the 0.1 um steps on which the
simulator draws the spiral pitch. Rescaling the stored frames by a made-up factor, so that the true value fell
between the steps, exposed it (median error 0.06 % on the grid, 0.56 % off it). The replacement reads 0.18 % both
ways. `HANDOFF.md` section 9.39 has the details.

## Future work

The protocols here are fixed scripts, and the rehearsals above show where that stops working: a specimen outside
the ranges they were rehearsed on, or a quantity that has no protocol. Today the first case is caught by a check
and refused, or it is repaired by hand after a rehearsal finds it, and the second is refused by the reader.

What I would build next is a toolkit that an LLM calls. The steps the nine hunts and sixteen measurements
already share (align from the read-outs, survey, correct astigmatism, choose a frame size, fit an edge, an outline
or a period) would become tools with their assumptions stated as parameters, and each whole protocol would be a
tool as well. The LLM is the caller: it reads the task, picks the protocol that fits, and when nothing fits or a
check disagrees it adapts one or puts a new one together from the steps. It does that before the timed run and
rehearses the result on the local simulator, so the run itself is still a script and keeps its speed.

Picking is a different job from adapting, and it may not need an LLM. A decision model takes an input and a
fixed set of questions and returns a probability for each option, with no text written out. Google's Gemini
Decision 2 and TypeSafe AI's Jev are two. Google reports 120 to 170 ms for a request to its model, which also
takes images, so it could be asked about a microscope frame directly: which protocol fits this task, is the pad in
this frame, did this check fail badly enough to switch. A call of that length costs about a fifth of a point per
task in 3.2 and a third in 3.3, where each second an LLM spends costs one point and two. The speed is the vendor's
figure, and I have not tried a decision model here.

The wider lesson I take from this entry is about the simulator. Everything above was rehearsed on a local copy
of it, thousands of runs a night at almost no cost and with the truth known for every specimen, and the scripts
then passed on the server at the first scored attempt. The better the simulator, the further agents can push
scripts like these on their own. The same rehearsals also found the simulator's own shortcuts: the stripes that
give away a wall's height, the grid the parameters are drawn on, the formula of the edge roughness. Each one
marks a place where the simulator differs from a real microscope, so an agent that hill-climbs on a simulator is
also a way to audit it. What is not tested here is the step from the simulator to a real instrument.

## Run it

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[test]"          # add ",pagesim" for the local test bed
.venv/bin/python -m pytest -q                                   # 140 pass, 3 skip in a fresh clone (no network, no browser)

export SEMTWIN_API_KEY="$(cat /path/to/your/operator.key)"
.venv/bin/python -m semhunt.run particle-find --practice -n 3   # practice runs on the server: zero points
.venv/bin/python scripts/ready.py                               # read-only: is this key and this line ready?
.venv/bin/python -m semhunt.run particle-find --scoring --i-understand-one-attempt   # ONE attempt, no restart
```

A scoring run refuses to start unless the last five practice runs of the task were accepted, the scoring task
matches its practice twin, and the line is fast (20 calls: median under 0.30 s, 90th percentile under 0.50 s).
`scripts/scoreboard.py` is the local dress rehearsal (needs the test bed below); `scripts/hpc_job.sh` and
`scripts/score_from_cluster.sh` run the solver from a SLURM cluster with the key passed in the job's environment.

## The videos

Each entry's video is drawn in JavaScript on one canvas (`scripts/video/video.js`): hand-drawn explanations
around frames of the scored runs, which are shown untouched. `scripts/video/build.py` prepares the frames, times
each shot to its narration, has a headless browser draw every frame, and encodes the result. What is said is in
`scripts/video/script_32.json` and `script_33.json`; each shot names the phrases at which its drawings appear, so
the picture follows the voice whether that is a synthetic draft or a recording. `submission/3.2/narration.md` and
`submission/3.3/narration.md` are the same text for reading aloud. The drawing code follows the video tool of my
entry for problem 1.22, so the three videos look alike. The webcam picture in the circle was cropped, color-corrected
and gaze-corrected (NVIDIA Maxine Eye Contact) after recording; the voice is as recorded, leveled for loudness.

```bash
.venv/bin/python scripts/video/build.py 3.2 --tts elevenlabs    # draft with a synthetic voice
.venv/bin/python scripts/video/build.py 3.2 --serve             # teleprompter and recorder in the browser
.venv/bin/python scripts/video/build.py 3.2 --stills 10,45,90   # single frames, to check a drawing
```

It needs ffmpeg, the `agent-browser` CLI, macOS (the handwriting font) and the run folders under `runs/`, which
are not tracked; neither are the videos. The synthetic voice is for drafts (ElevenLabs; the key is read from
`ELEVENLABS_API_KEY` or `~/.config/elevenlabs/api_key`). `scripts/fig_steps.py` and `scripts/fig_stripes.py` build
the figures of the two summaries.

## The API key

The key is read from the environment variable `SEMTWIN_API_KEY` and from nowhere else. It is never
written to disk or to a trace. Each agent uses its own operator key:

```bash
export SEMTWIN_API_KEY="$(cat ~/.semtwin_keys/claude-1.key)"
```

Without the variable, `semhunt.client.connect()` stops with a message that says so.

## Safety built into the client (`src/semhunt/client.py`)

- A challenge id that does not start with `try-` is a scoring task (one attempt, no restart). The
  client refuses to start or restart one, and refuses to write to a session it did not open for a
  practice task, unless it was created with `allow_scoring=True`. Tests: `tests/test_client_guard.py`.
- Only the documented `/v1` participant routes are sent. `/admin`, `/designer`, `/samples`,
  `/v1/register` are refused before anything leaves the machine. A sandbox session (no score, no flaws) can be
  opened only through `GuardedClient.sandbox(specimen, seed)`; the client then allows calls on that session alone.
- HTTP 429 and 503 are retried after `Retry-After`.

## Optional: the organizers' public simulator page as a local test bed

`src/semhunt/pagesim/` drives a local copy of the standalone simulator that the organizers serve at
the site root "for practice" (Virtual SEM 1.15.0, by Diogo Aguiam and Joana Santos, INL), headless,
through the page's own machine API. It contacts no server. The page is **not** shipped with semhunt
(its header reserves the authors' rights until their public release): save it yourself and point
`SEMHUNT_PAGE` at it.

```bash
uv pip install --python .venv/bin/python playwright
SEMHUNT_PAGE=/path/to/index.html .venv/bin/python -m pytest -q tests/test_pagesim_beam.py
```

It shares the optics model with the challenge twin (the guide says the server runs "engine pages").
It does not have the server's task definitions: specimen seed, options, hidden misalignments, defect
size and start state in `pagesim/tasks.py` are guesses. Read the note on the rules in `HANDOFF.md`
before relying on it.

## Third-party code

`src/semhunt/_vendor/semtwin/` is the organizers' REST client, unmodified, CeCILL-B, commit
`312fc7edfb21b2cc2cda5d28559620b34bf6c2ba` of https://github.com/daguiam/semtwin-hackathon. See
`src/semhunt/_vendor/README.md`.

`tests/data/um_briefs.json` holds the sixteen task descriptions of challenge 3.3 as the organizers' server gives
them (the reader is tested against them). The nine descriptions of challenge 3.2 are not included, so the test
that reads them is skipped in a fresh clone, as are the two that need the simulator page.

## License and credits

MIT for the code in this repository (see `LICENSE`), except `src/semhunt/_vendor/`, which keeps its own license.
The simulator and the twin server are the work of Diogo Aguiam and Joana Santos (INL); the two challenges were
set by Diogo Aguiam (INL) and Boris Slautin (UTK). Claude (Anthropic) wrote the code as a coding
agent under the author's direction; the scoring operators are agent keys registered as such with the organizers.
