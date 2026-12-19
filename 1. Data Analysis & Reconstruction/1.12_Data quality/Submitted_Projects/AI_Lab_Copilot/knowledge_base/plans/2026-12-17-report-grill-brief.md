# Brief for the report grilling round (2026-12-17 afternoon)

Updated: 2026-12-17T15:30:00+01:00 (session `Hack_Supervisor`, PC Tim). Status: **active**. For the session `GrillMe_New`
(PC Nick, cleared, starts empty).

## Task, in the users' words
"Wrapping up the results and understanding everything", then the "2 page report". The grilling round helps the user to
understand the final version and its numbers on a high level, and to decide what goes into the report. At the end the
session reports the decisions back to `Hack_Supervisor`, who drafts the report as a LaTeX file (the user copies it into
their own Overleaf project). Publishing (14 open questions of the session `Publish`) is a SEPARATE grilling round later;
do not open it here.

## How to run it
- Use the skill `grilling` (rounds; each question numbered, with a recommended answer, worded so that "yes" accepts it).
- Rules for talking to the users: short, simple words, recommendation with pro and con, no emojis, full text only when asked.
  Facts are your job: look them up in the files below, never ask the user for a number.
- Two parts. Part 1, understanding: walk the user through the solution and each number below, one block at a time (what the
  tool does, what the number means, on which data). Check their understanding; correct wrong pictures plainly (examples from
  today: the tuning tool is a search, not a trained model; the speed planner is a rule; nothing is tuned "live", the tuning
  runs once before the scan). Part 2, decisions: what goes into the two pages, in which order, which figures, which numbers,
  what goes to the outlook, what is left to tour and README.
- Mark every number as it is marked here ("track's own" or "rerun by supervisor"). Do not rerun anything and do not edit
  result files. If two files disagree, name both and send the conflict to the supervisor.
- Output at the end, sent to `Hack_Supervisor` and saved as a session note in `knowledge_base/sessions/`: the agreed outline
  (sections with word budget), the list of numbers with source file, the figures, the sentences the users fixed word by
  word, open points. Commit your own files by path; the supervisor pushes nothing for you, PC Nick pushes itself.

## Fixed decisions (users, today); do not reopen
- Video: version 9 is final and locked. The report must match the voice: "transformer-based model", "based on the live
  quality estimate the agent decides", "vary the speed within one line", "general MCP server".
- Tip-shape network: the 06:30 network `t13` stays (weights `copilot/learned/models/t13_free_shape.pt`, the video was
  recorded with it). The report quotes its numbers on the HELD-OUT set. One sentence: a further day of training gave a
  small, consistent gain (0.05 to 0.1 nm), within the noise of the test. `t13b`, `t13c` weights are not published.
- Report leads the tip-shape part with faceted pyramids and the second-apex test, keeps "tips it has not seen", and names
  in one sentence that the method was changed once at step 5,000 of the training.
- Sentence, report and README: "The alarm is scored on the organisers' official validation scans. The live scene runs on
  our own digital twin, because the agent must act while the scan is running; the same tools are used in both."
- q1 sentence: "A network trained on such searches proposes settings from a single scan with about the same time saving;
  we use it as a start point for the search, since alone it lost contact in 2 of 142 simulated cases."
- Speed network: "We also trained a network to predict the next scan line for the speed planner. In simulation it matches
  the rule-based planner but does not beat it: the rule is already within a few percent of what knowing the next line
  exactly would give."
- Report shows the classical and the ML method side by side for tuning and speed; states that the recorded run used a
  constant, tuned speed. Outlook sentence: "On hardware, a model trained on such searches could propose settings from a
  single scan and save the trial scans."
- Confidence sentence: "The network also says how sure it is: its own error estimate sorts the real errors well within
  each kind of scene (rank correlation 0.87 to 0.89 on simulated scans with tips it never saw), and it is high on flat
  scenes that do not show the tip."
- Style: show what works and what it gives the user; limits as a short outlook; "simulated" must be said; "tip error
  unknown" on real data (never "tip not judged"); graphite stays out of the 1.12 text.
- Format: organisers want ONE repository and TWO submission forms; README and report have two parts, "Regarding challenge
  3.10" and "Regarding challenge 1.12". Present draft: `results/supervisor/report_draft_2026-12-17.md` (about 1,120 words,
  target about 1,000; its evidence table at the end names the source of each older number).

## The numbers (all on simulated scans unless said)
### Challenge 3.10, tip alarm (`model_v3.npz`)
- 30 of 40 tip changes found at the level set the organisers' way, no false alarm on the 10 undamaged scans; organisers'
  baseline 2 of 40. At our single blind level: 31 of 40 with 2 alarms on the 10 undamaged (rerun by supervisor,
  2026-12-16). Both are right; say which level. Macro-F1 0.70 against 0.10; mean delay 149 against 409 lines (check how
  misses are counted before quoting). Sources: `results/track_a/writeup_3_10_draft.md`, `results/track_a/official_table.json`.
- Double tips: by the organisers' labels about one in eight changes nothing in the image. Observable double tips found:
  "5 or 6 of 9" is NOT settled; see part B of the evidence table in the report draft and settle it or leave it out.
### Tip shape (track T, track's own numbers)
- Fixed wordings and older numbers: `results/track_t/report_text_track_t.md` (240 fresh simulated damaged scans; tip shape
  scored on 240; radius RMSE on the 102 blunted or fractured).
- Held-out set (fixed in code before scoring, scored once; `results/track_t/t13_free_shape_heldout.json`), error in nm,
  network `t13` / best round tip: demo scene with new tips 1.13 / 0.91 / 1.03 at 48 / 128 / 308 lines against 2.44; blind
  reconstruction 4.39 at 128 lines, 2.10 at 308; spikes and pillars 1.36 / 2.33; pyramids (kind never trained) 1.78 /
  3.05; round tips 0.91 / 0.57; organisers' surfaces 2.87 / 2.46 and sparse surfaces 1.92 / 1.71 (round tip better there:
  outlook); organisers' damaged tips 2.24 / 2.03. Side right 100 %, side and at least half the size 93 % (demo, 128 lines).
- Second apex on t10's test set: 35 % separable against 2 % for the earlier network; demo double tips 80 %; false second
  peaks on unchanged tips 17 % (`results/track_t/t13_on_t10.json`).
- Speed: 0.29 s per call on the CPU; GPU and CPU agree to 0.002 nm.
- Day runs: `t13b` no gain and fails the swap rule (5 of 10); `t13c` 0.05 to 0.1 nm better in every row, gate passed,
  9 of 10; within noise (`t13b_free_shape_heldout.json`, `t13c_last_heldout.json`, `t13b_gate.txt`, `t13c_gate.txt`).
### The agent and the recorded run (track B, track's own)
- Recorded run n24 (video scene): tuning tool called once before the scan, 25 simulated trial scans on a test patch in
  4.2 s; speed 3 to 11 lines/s, Ki 4000 to 10000, scan time 176 to 52 s. Tip error of the network's shape in that run
  0.90 nm (classical shape in the same scene 1.76 nm). Gate: `results/track_b/tip_gate_t13.txt`.
- Agent kept the tip in 9 of 17 recordings (7 of 11 classical, 2 of 6 network). Agent right in at least 30 of 36 test
  runs against 24 for a fixed threshold. Page `knowledge_base/plans/track-b-sim-control.md`.
- "On simulated lopsided tips the network's shape is within about 1.2 to 2.2 nm rms of the true tip; the delivered tip is
  7.5 nm off" (track B's text; check against the held-out numbers above before using both).
### Challenge 1.12, image quality score (track Q, track's own)
- Method and approved long form: `results/track_q/writeup_1_12_draft.md` (lines 68 to 123); code `copilot/quality/metrics.py`.
  Noise from the part of trace and retrace that does not repeat; tracking error from the error channels; smallest
  reliable detail where the error reaches 0.7 of the structure height (11 to 25 nm on the real scans, 15 nm for the video
  scan); tip only bounded (at most 40 nm) on real data: "tip error unknown".
- Tuning search (`copilot/quality/tune_settings.py`): a search, 33 to 38 scans in full; "1.4 to 2.8 times faster" is track
  Q's measure. Do NOT mix with q1's measure below.
- Speed planner (`copilot/control/speed.py`, rule-based): on fresh seeds saves 56 to 73 % scan time at 4 Hz, 51 to 65 % at
  8 Hz, 38 to 43 % at 16 Hz on microstructures; our implementation of the tuned rule from the literature (Nguyen, Actuators
  14:262, 2025) 30 to 55 % at 4 Hz, 27 to 51 % at 8 Hz, 18 to 35 % at 16 Hz (`results/speed_net/s1_test_w1.txt`, default
  gains; corrected 15:45 after `GrillMe_New`'s check: the earlier "27 to 55 %" covered 4 and 8 Hz only). Quote ONE rate as
  a pair, e.g. 8 Hz: planner 51 to 65 %, rule 27 to 51 %. On rough silicon the planner saves nothing (outlook).
### Today's ML side runs (tracks' own)
- q1 settings predictor (`results/q1_tune_net/q1_text.md`, `test_result.txt`): 142 cases; times faster against each case's
  own start, median: search 2.14 with 33 scans, network alone 2.08 with 1 scan, network plus short search 1.98 with 7
  scans; lost contact 0 / 2 / 1 of 142. Pass rule not met (lost contact only). Setpoint output learned nothing.
- Speed network (`results/speed_net/`): better than the rule in 17 of 41 cells, equal 16, worse 8, mean +0.2 points: a tie.

## Known open points to settle in the round
- Double tips "5 or 6 of 9".
- Track B's "1.2 to 2.2 nm" against the held-out numbers: one consistent statement.
- Which figures (two pages leave room for about two or three).
- Word budget per part; what moves to tour and README.
- Affiliation and credits line (organisers' code, MCP logo, Nanosurf pictures).
