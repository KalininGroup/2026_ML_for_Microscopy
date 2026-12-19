# Session: grilling round on the HTML guide, agreed change list for `tour/index.html`

- Checkpoint: 2026-12-17T21:05:00+01:00
- Tool: Claude Code (session `GrillMe_New`, PC Nick), skill `grilling`
- Task / plan: order of `Hack_Supervisor` of 2026-12-17 evening; basis: [report outline](2026-12-17-170000-pc-nick-report-grill-outline.md),
  [brief](../plans/2026-12-17-report-grill-brief.md), report `results/supervisor/report/report.tex` (version 008 plus the
  correction of commit `880c76f`)

## Outcome

The grilling round with the user on PC Nick is finished (three rounds, 27 questions). Everything in "Agreed change list"
is decided by that user unless it stands under "Set by this session, not put to the user" or "Open points". This session
did not edit `tour/index.html`, reran nothing and edited no result file. An implementing session makes the changes; the
supervisor and the user iterate on the result.

## Decisions and findings

### The user's guiding line

"HTML explains the 2 page report better and more visually with maybe some added stuff that didn't fit into the report."
The guide is the project page; it does not describe the repository. Layout of the repository, file lists and development
notes stay in the README. The report's wording is the rule for every stop.

### Agreed change list

Stops are named by their present route and number in `tour/index.html` at commit `c4137d8` (for example "3.10/4").

#### A. Whole page

1. Name: "Scan co-pilot" goes everywhere (brand top left, `<title>`, `document.title` strings, meta description, start
   text). New brand: "AI-Lab Copilot". Title of the page: "AI-Lab Copilot: real-time tip-degradation detection and
   reference-free image quality for AFM".
2. Authors in the report's order, with affiliation, wherever the byline stands (start screen, credits stop): "Niclas Tim
   Przibylla and Tim Seifert. Institute of Applied Physics, AG Schlickum, TU Braunschweig, Germany. Microscopy Hackathon 3,
   December 2026." The words "Microscopy Hackathon 3" link to https://kaliningroup.github.io/mic_hackathon_3/ (address
   answered with HTTP 200 on 2026-12-17; the user did not object to it).
3. Order of the routes, in the top menu, on the start tiles and in the "Next" chain: The agent, Challenge 1.12, Challenge
   3.10, Run it. The top menu and the tiles keep the direct entry to 3.10 and 1.12. Chain of the pager: last agent stop to
   1.12/1, last 1.12 stop to 3.10/1, last 3.10 stop to the run-it route, last run-it stop to the start screen.
4. Wording: where the report has the sentence, take it word for word; elsewhere use the report's vocabulary. Headlines stay
   full-sentence claims. Word list: asymmetric (not lopsided); detects (not finds); acquires (not draws); feature (not
   object); trace and retrace (not forward and backward pass); repeated scan (not repeat scan); location (not spot);
   demonstration scene (not demo scene); unconstrained height map (not free height map); deconvolution with the estimated
   tip (not "tip removed", "image repaired"); intact tip (not fresh tip); previous network (not earlier network); threshold
   set by the organisers' procedure (not "alarm level set the organisers' way"); type of damage (not kind of damage);
   conservative default settings (not cautious); tip-sample contact. The agent's own quoted reasons in the 36-run
   explorer stay unedited.
5. The three stops "Run it, outlook" (3.10/7, 1.12/8, agent/5) are removed. Commands stand only in the run-it route, the
   outlook only on one outlook stop. Each of the first three routes ends with two buttons: the next route, and "Run it".
   23 stops become 21 (agent 4, 1.12 7, 3.10 6, run it 4); the stop counts on the tiles change with it.
6. No marks "not in the report" on the extras.
7. Nothing may say "tested on a fresh PC" (unchanged; the present page does not say it).

#### B. Start screen (what a jury member sees first), top to bottom

1. Title (A.1), byline (A.2).
2. Text, from section 1 of the report, word for word: "An atomic force microscope (like any scanning probe microscope)
   acquires its image line by line. A damaged tip or poorly chosen instrument settings are usually noticed only after the
   scan, and only by the operator. We present a set of tools that can be used during the scan, either by the operator or by
   any AI agent that supports the Model Context Protocol (MCP). The tools are independent of each other: a reference-free
   image-quality score, a tuning of the instrument settings, a variable scan speed, a tip alarm, a tip-shape estimate and a
   report."
3. The three main results as three big numbers, each with the report's sentence below it:
   - "30 of 36": "Given the tools, the agent takes the correct action in at least 30 of 36 test runs; a fixed threshold on
     the score does so in 24."
   - "40 of 40": "In all 40 real scans provided by Nanosurf, feedback lag reduces the image quality more than noise does."
   - "30 of 40": "The alarm detects 30 of 40 tip changes on the organisers' validation scans; the organisers' baseline
     detects 2."
4. Scope line, as in the report: "Scope: the 40 Nanosurf files are real scans and belong to challenge 1.12 only; all other
   results are from simulated scans."
5. Two buttons: "Watch the demo" to https://youtu.be/oBjXDITYfa0 and "Report (PDF)" to `../report/AI-Lab_Copilot_report.pdf`.
6. The report's overview figure (figure 1: operator, agent, MCP server with seven tools, the five tool symbols with the
   challenge numbers, blue for a trained model) replaces the scan-line drawing on the start screen. Caption as in the
   report: "System overview, with the symbols of the demo. Blue: trained model; black: classical method. For tuning and
   speed the classical method is in use and a trained variant was evaluated. Grey numbers: the challenge a tool addresses.
   Operator and agent call the same tools." The scan-line drawing stays on 3.10/1.
7. Four tiles in the new order: The agent (wide), Challenge 1.12 and Challenge 3.10 side by side, Run it (wide).

#### C. Route "The agent" (4 stops)

- **agent/1 "Seven tools":** stays. Keeps the fixed sentence "The alarm is scored on the organisers' official validation
  scans. The live scene runs on our own digital twin, because the agent must act while the scan is running; the same tools
  are used in both." Add: every tool can also be called without an agent.
- **agent/2 "The recorded scene":** figure changes: `results/supervisor/report/fig_tip_combined.png` replaces the video
  frame `tip_vs_true`. Caption as in the report: "Left: error of the tip estimate over a recorded simulated scan, and the
  tip at its end, estimated (blue) beside true (grey). Right: a second asymmetric tip not seen in training, the median case
  of the held-out set. The two errors use different measures (left: rms over the tip, median after the change; right: mean
  absolute deviation). The true tip is known in simulation only." Lines: the fixed sentence on the recorded run ("Before the
  recorded scan the agent called the tuning tool once: ... The scan then ran at this constant, tuned speed."); "After the
  alarm at line 211, the estimated tip deviated by 0.90 nm from the true one; deconvolution with it reduced the image error
  from 2.87 to 1.68 nm."; "The tip estimate is displayed to the operator; the agent decides from the live quality estimate
  and the operator's goal. Here the goal was to count features, and the agent kept the tip." The line "kept the tip in 9 of
  17 recordings" leaves the guide (it stays in the README). A button "Watch the demo" to the YouTube link.
- **agent/3 "Goal decides" (36-run explorer):** stays. New line, fixed word by word: "The agent exchanged the tip in 18 of
  the 36 runs, each time as the goal required. It kept the tip in the other 18; 12 of these are correct under the strict
  count, all 18 if only real features count."
- **agent/4 "Judgement against a threshold":** headline in the report's words ("at least 30 of 36 ... a fixed threshold on
  the score does so in 24"). The switch between the two readings and the button to the judgement page stay. New line, fixed
  word by word: "Test design: 36 simulated runs on one kind of sample, with Claude Code as the agent. In every scene the tip
  change is detected before the agent decides, so the test measures the judgement alone."
- **agent/5:** removed (A.5).

#### D. Route "Challenge 1.12" (7 stops, order unchanged)

- **1.12/1 "The repeat scan as label", 1.12/2 "Noise or feedback lag" (40 points, four groups), 1.12/3 "One page per
  scan", 1.12/7 "Criterion for tip degradation":** content and figures stay; texts in the report's words (paragraphs
  "Image-quality score", "Detail against noise and artifacts", "Criterion for tip degradation"). "Tip error unknown" stays.
- **1.12/4 "The score as a reward":** stays, with the report's corrected sentence: "Relative to our conservative default
  settings, the search finds settings that are 1.4 to 2.8 times faster at equal true image error, using 33 to 38 trial
  scans." The per-sample values (1.4 / 2.8 / 2.3) stay. No number of the settings network on this stop.
- **1.12/5 "Speed within one line":** the comparison with the rule of Nguyen et al. becomes a chart (the user: "as a
  plot/figure, not in plain text"). For 4, 8 and 16 lines per second two rows each, our planner (blue) and the rule (grey);
  every microstructure class one dot, a bar from the lowest to the highest value. Drawn in the page, from
  `results/speed_net/s1_test_w1.txt`, the three blocks "default gains", columns `planner` and `nguyen_t`, medians of the six
  classes lines, trenches, vias, steps, pillars, mixed (time saved in %):
  4 Hz planner 67, 56, 71, 73, 69, 65, rule 46, 30, 52, 55, 48, 48; 8 Hz planner 57, 51, 62, 65, 61, 58, rule 38, 27, 48,
  51, 43, 45; 16 Hz planner 39, 38, 42, 43, 40, 40, rule 24, 18, 33, 35, 28, 32. The present table moves under a fold
  "Values as a table". The fixed speed sentence, the reference [1], the 16 Hz row and "on rough silicon the planner saves
  nothing" stay. The user agreed "for now" without having seen the chart.
- **1.12/6 "Classical and machine learning":** the two tables become charts, the tables move under a fold. Tuning: three
  rows (search, network alone, network plus short search) with bars for "times faster" (2.14 / 2.08 / 1.98) and beside them
  "trial scans needed" (33 / 1 / 7); lost contact (0 / 2 / 1 of 142) as small text. Speed: 41 dots, coloured network better
  17, equal 16, worse 8. The two fixed sentences (settings network, speed network) and the note that these tuning numbers
  are measured against each case's own start settings stay. The stop stays separate, so that 2.14 never stands beside "1.4
  to 2.8". The sentence "On hardware, a model trained on such searches could propose settings ..." moves to the outlook stop.
- **1.12/8:** removed (A.5).

#### E. Route "Challenge 3.10" (6 stops)

- **3.10/1 "How the alarm works":** stays, with the drawing. Report's sentence: "For every new line the alarm computes
  features that compare its sharpness with earlier lines; a tree-ensemble classifier trained on simulated scans converts
  them into a damage probability."
- **3.10/2 "Alarm against the baseline":** stays (30 of 40 against 2, median delay 51 against 358 lines, macro-F1 0.70
  against 0.10, the organisers' 50 validation scans, threshold set by the organisers' procedure). Added as its own line,
  kept apart from the first threshold: "With the single threshold of our blind-test command, fixed in advance, 31 of 40
  changes are detected in time, with 2 alarms on the 10 undamaged scans."
- **3.10/3 "Tip shape":** text from the report's paragraph "Tip geometry after onset", without the sentence on the second
  apex (it moves to 3.10/6). The chart changes: first the network against the best-fitting round tip on the held-out set
  (pyramidal tips 1.78 against 3.05 nm; demonstration scene 1.13 / 0.91 / 1.03 nm at 48 / 128 / 308 lines after the alarm
  against 2.44 nm; source `results/track_t/t13_free_shape_heldout.json`). Below it the two present bar pairs (radius error
  7.8 against 12.1 nm, 20 scans; image error 2.7 against 3.6 nm, 34 scans), labelled as in the report: "On the organisers'
  validation scans, the network version used by the blind-test command".
- **3.10/4 "The full held-out table":** the table stays first and gets a column "Network closer in" (share of windows):
  demonstration scene at 128 lines 100 %; asymmetric tips on spikes and pillars 83 %; pyramidal tips 91 %; round tips 43 %;
  asymmetric tips on the organisers' surfaces 48 %; on sparse surfaces 49 %; the organisers' damaged tips 34 %. Below the
  table a button "Show the spread" opens the violin plot `results/report_grill/fig_tip_error_violin.png`, with this
  sentence beside it, fixed word by word: "The best round tip is fitted to the true tip, a bound no method reaches without
  the truth. The plot shows medians, the table means." Before use the plot gets two fixes (owner of the script
  `results/report_grill/make_fig_tip_error_violin.py`: session `ToBeAnounced`): labels "asymmetric" in place of "lopsided",
  and the rows in the order of the table (demonstration scene first). The line on the false second peaks (17 %) moves to
  3.10/6. The lines on the blind reconstruction, the confidence (fixed sentence) and the further day of training (fixed
  sentence) stay.
- **3.10/5 "What a double tip does" (sliders):** stays.
- **3.10/6 "The organisers' double tips":** headline in the report's words ("According to the organisers' labels, about
  one double tip in eight leaves the image unchanged"). The two lines "Where a separate copy is visible, our network gives
  the position ..." and "It learned the position from windows ..." go. In their place: "A second apex is located in 35 % of
  the windows of an earlier test set, where our previous network reached 2 %, and in 80 % in the demonstration scene." and
  "On unchanged tips the network shows a false second peak in 17 % of the cases." The line "Of the 9 observable double tips
  in the validation scans the alarm detects 5, the baseline none" stays. No double-tip recording and no still of it.
- **3.10/7:** removed (A.5).

#### F. Route "Run it, demo, outlook, credits" (4 stops)

- **Stop 1 "Run it in three steps"**, new order of the steps (the user: "I was wrong before"):
  1. Repository: https://github.com/TimS57gtw/MiniMagic_MicHack26 (clone it, or download it as a zip and extract it); run
     every command from its root folder.
  2. Environment from the file inside it: `conda env create -f environment.yml`, `conda activate microhack` (installs on a
     machine with an NVIDIA graphics card). For the 3.10 command alone the small `copilot/detect/environment-cpu.yml`
     (environment `tip-alarm`), with and without a graphics card.
  3. One command per demo, as on the present stop: 1.12 `python -I copilot/quality/report_page.py scan.nhf`; 3.10 set
     `AUBURN_ROOT` to the extracted package (the folder with `code/` and `data/blind_test/`), then
     `python -m copilot.detect.blind`, which handles all 50 scans at once and writes `predictions.csv` and
     `predictions.png`; the agent scene without Claude `python -m copilot.mcp.demo --rule --goal high-quality --brain real
     --speedup 4`. The notes for PowerShell, Linux and macOS, `--split val`, the 1.12 command needing the full environment,
     and the pointer to `copilot/mcp/README.md` stay. The user: jury members will probably use an AI assistant to run the
     code; the steps should still be as easy and clear as possible.
- **Stop 2 "The demo video":** new title; a button to https://youtu.be/oBjXDITYfa0 (a link, no player built into the page;
  the page keeps making no network requests). The link to the local file `video/final_h24_net_v9_picture.mp4` goes. The
  table "symbols of the video and the seven MCP tools" and the fixed sentence on validation scans and digital twin stay.
- **Stop 3 "Outlook"** (new): the report's outlook, word for word: "The next step is hardware: the adapter for Nanosurf
  instruments is complete but untested on an instrument. There, a model trained on parameter searches could propose
  settings from a single scan and save the trial scans. Scans of one sample at varied speed and gain would test the score
  and the tuning on real data, since the 40 files share nearly the same settings. The tip network performs best on the kinds
  of scene it was trained on; a single network for all sample types is the next step. A change of the tip shape is
  observable only where the tip meets structure; on nearly empty samples about half of the changes remain undetected."
  Nothing else: the other outlook lines of the three removed stops go.
- **Stop 4 "Credits and reference":** as now, with the byline of A.2.

#### G. Figures

- Added: the overview figure of the report (start screen); `results/supervisor/report/fig_tip_combined.png` (agent/2);
  `results/report_grill/fig_tip_error_violin.png` (3.10/4, behind a button, after its two fixes); three charts drawn in the
  page (speed against the rule of Nguyen et al., tuning classical against ML, speed network against the rule; 3.10/3 gets
  one more bar group).
- Dropped: the video frame `tip_vs_true`; the scan-line drawing on the start screen (it stays on 3.10/1).
- Not added: the double-tip recording (`g1_double`, `g2_double`) and its stills.
- Unchanged: `repeat`, `page`, `tune`, `official`, `dt_examples`, `dt_other`, `judgement`, `scene_blunt`, `scene_double`.

#### Extras that stay out of the guide (README only)

The guard against smoothed images; the lost-contact rule; the older second-apex numbers (43 %, 81 %, 1 to 4 %); "kept the
tip in 9 of 17 recordings"; the sentence on step 5,000 of the training.

### Set by this session, not put to the user (say so if not wanted)

- The overview figure exists only as TikZ in `report.tex`. Proposal: rebuild it in the page from the pictures in
  `results/supervisor/report/` (`operator.png`, `agent.png`, `mcp.png`, `tool_*.png`) as data URIs, with the report's
  labels, so the page stays one file.
- 3.10/4, hint above the table: it says "rms error of the tip height map". The held-out error is the mean absolute
  deviation after the best sideways shift (`scratches/t13_free_shape.py`, `aligned_error`; note in
  `results/track_t/t13_free_shape_heldout_per_window.json`; the report's caption of figure 3). Correct the hint.
- The column "Network closer in" has no value for the demonstration scene at 48 and 308 lines: the per-window file holds
  only the 128-line row. Leave these two cells empty.
- "Median delay 22.5 lines" at our own threshold stood only on the removed stop 3.10/7; it is not in the report and leaves
  the guide (it stays in `copilot/detect/README.md`).
- Credits stop: the MCP symbol is now also in the overview figure ("in the overview figure and the video"); add the
  reference for the blind reconstruction named on 3.10/4 (J. S. Villarrubia, J. Res. Natl. Inst. Stand. Technol. 102, 425
  (1997), as in the README draft).
- agent/2: one clause for the number in the new figure, "assuming the tip as delivered gives 7.5 nm".
- Report PDF: copy `results/supervisor/report/report_preview.pdf` (version 008 plus the correction of commit `880c76f`) to
  `report/AI-Lab_Copilot_report.pdf`. The user said "for now take v9"; this session read that as the newest report PDF in
  the repository. The user replaces the file when the report changes.

### Open points

- The user has not seen the three new charts and the rebuilt overview figure; review in the iteration.
- Violin plot: the two fixes (labels, order) by the owner of its script.
- The public repository https://github.com/TimS57gtw/MiniMagic_MicHack26 is still empty; the guide prints its address. The
  user wants to publish to it later; printing the address does not touch it.
- For the publishing round, not for this change list: `publish/README_public.md` still says "Scan co-pilot", has the
  authors in the other order, and links the file `video/final_h24_net_v9_picture.mp4`, which is not in the repository (8.7
  MB, in the external render folder).

### Findings of this session, sent to the supervisor during the round

- Tuning: the guide said "at equal true error", the report "at equal estimated error". Settled by the supervisor from
  `results/track_q/tune_report.txt`: the guide was right; report corrected (commit `880c76f`).
- Violin plot: the stored held-out file had only means per row; the plot needed the per-window errors. Built by session
  `ToBeAnounced` (commit `b075bb4`); its row means match the stored means to 6 decimals (their statement). This session's
  opinion, given to the user on request: no new result; useful as proof of honesty; hence behind a button, with the share
  of windows as a table column.
- Network and double tips (user's question): t13 locates a second apex in 35 % (previous network 2 %) and in 80 % in the
  demonstration scene, false second peaks 17 %; on the organisers' double tips of the held-out set (24 windows) the median
  error is 5.0 nm and the median case draws one blunt tip (`results/report_grill/fig_tip_gallery.txt`, `.png`). Text yes,
  no picture.
- Exchange counts (user's question), counted from the run table copied into the guide
  (`results/track_b/judgement_36_runs.txt`): 18 exchanges, all right; 18 times kept, 12 right under the strict count, 6
  (double tip, heights) right only if ghosts are left out.

## Evidence and validation

Read only: `tour/index.html` (all 23 stops, picture data left out), `results/supervisor/report/report.tex` and
`report_preview.pdf`, `publish/README_public.md`, the files named above. Checked on PC Nick: `copilot/detect/blind.py`
writes `predictions.png`; `environment.yml`, `copilot/detect/environment-cpu.yml`, `copilot/quality/report_page.py`,
`copilot/mcp/demo.py` exist; the hackathon address answers. Not verified by this session: the violin plot's match with
the stored means (taken from its author), the shares "network closer in" (supervisor's message), that the three commands
run (not run here).

## Working state at checkpoint

Branch `main`, in step with `origin` at `b075bb4` before this checkpoint's commit. New: this note; changed:
`knowledge_base/sessions/index.md`, `knowledge_base/log.md`, `knowledge_base/current-task.md`. Untracked on PC Nick, not
this session's: `copilot/learned/models/t13b_free_shape.pt`, six pictures in `video/sketches/`. No process of this
session is running.

## Handoff

Next concrete action: `Hack_Supervisor` hands the change list (sections A to G and "Set by this session") to an
implementing session for `tour/index.html`; the user then reviews the page locally and the list is iterated. The
publishing round (README, repository clean-up, the copy) comes later, after the second user has finished his changes.
