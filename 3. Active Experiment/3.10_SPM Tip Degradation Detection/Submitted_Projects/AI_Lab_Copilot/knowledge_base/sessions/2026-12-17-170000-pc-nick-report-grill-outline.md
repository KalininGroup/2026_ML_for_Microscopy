# Session: report grilling round, agreed outline for the 2-page report

- Checkpoint: 2026-12-17T17:00:00+01:00
- Tool: Claude Code (session `GrillMe_New`, PC Nick), skill `grilling`
- Task / plan: [brief for the report grilling round](../plans/2026-12-17-report-grill-brief.md)

## Outcome

The grilling round with the user on PC Nick is finished: part 1 (understanding, 7 blocks) and part 2 (decisions, three
rounds). Everything below is decided by that user unless it is marked "open". Nothing was rerun and no result file was
edited. Two picture files were made from the committed scene video (see Figures). The supervisor drafts the report as a
LaTeX file from this note; the user called it a first draft that may still change.

## Decisions and findings

### Outline and word budget (about 1,000 words)

| # | Section | Content | Words |
|---|---|---|---|
| 1 | What it is: the agent and its tools | Operator states the goal; Claude Code acts through our general MCP server; the tools are separate and each runs without the agent; three headline numbers; overview figure | 120 |
| 2 | Regarding challenge 1.12 | Quality score on the 40 real files; tuning search and speed planner with the ML versions beside them; tip criterion | 310 |
| 3 | Regarding challenge 3.10 | Tip alarm; tip shape (network t13); double tips | 370 |
| 4 | All tools in one scan | Recorded run n24; 36-run judgement test; adapter | 130 |
| 5 | Outlook | Four lines, fixed below | 70 |

Order chosen by the user: agent first, then 1.12, then 3.10, as in the video. Headline numbers at the end of section 1,
one per prize: agent right in at least 30 of 36 test runs, fixed threshold 24; lag costs more than noise in all 40 real
scans; alarm finds 30 of 40 tip changes, baseline 2. The scope line says that the Nanosurf files belong to 1.12 only and
that all else is simulated.

### Title, authors, credits

- Title: the user wants it to begin "AI-Lab Copilot..." and did not give the rest. **Open:** proposal "AI-Lab Copilot: an
  AFM scan that watches its own tip and image quality". README draft and tour say "Scan co-pilot"; whether they are
  renamed belongs to the publishing round.
- Authors: Tim Seifert and Niclas Tim Przibylla, as in the draft (spelling not confirmed by the user: open).
- Affiliation, as given by the user: "Institute of Applied Physics, AG Schlickum, TU Braunschweig, Germany".
- Credits: simulator, scans, scoring code and baseline by Mohtadin Hashemi, Auburn University (3.10); the 40 scans by
  Héctor Corte-León and Hans Gunstheimer, Nanosurf (1.12); MCP logo; "Written together with Claude (Anthropic)".
- One reference, as a footnote, also in the HTML: Nguyen, Juma, Otieno, Nguyen, Lee, "A Preemptive Scan Speed Control
  Strategy Based on Topographic Data for Optimized Atomic Force Microscopy Imaging", Actuators 14(6):262 (2025). In the
  text: "our implementation of the rule of Nguyen et al. [1]".

### Numbers for the report, with source

All simulated unless said. Mark: (S) rerun by the supervisor, (T) track's own.

**Section 2, challenge 1.12**
- Base text: the cut version approved on 2026-12-16 (322 words), `results/track_q/writeup_1_12_draft.md` lines 46 to 66,
  shortened to the budget. Real data: 40 files, 33 scan pairs, prediction and measurement typically 0.01 apart; detail
  repeatable down to about 5 to 6 nm; noise grade 0.72 to 0.84, lag grade 0.60 to 0.70, lag costs more in all 40;
  smallest reliable detail 11 to 25 nm (15 nm for the scan of the report page). On real data: "tip error unknown". (T;
  recomputed on PC Nick 2026-12-16, unchanged.)
- Tuning search: "1.4 to 2.8 times faster at equal error", against our cautious default settings (S: 1.40 / 2.78 / 2.29;
  `results/track_q/tune_report.txt`). A search, 33 to 38 scans.
- Speed planner, both rates (user's wish), from `results/speed_net/s1_test_w1.txt`, default gains, six microstructure
  classes (T): 4 Hz planner 56 to 73 %, rule 30 to 55 %; 8 Hz planner 51 to 65 %, rule 27 to 51 %. Sentence fixed below.
- ML beside classical: the two fixed sentences of the brief (q1 and speed network), no table in the report; a small
  table in the HTML tour. Sources: `results/q1_tune_net/q1_text.md`, `test_result.txt` (search 2.14 with 33 scans,
  network alone 2.08 with 1 scan, network plus short search 1.98 with 7 scans; lost contact 0 / 2 / 1 of 142);
  `results/speed_net/s1_test_w1.txt` (better 17, equal 16, worse 8 of 41 cells, counted again by this session). The q1
  number is never set beside "1.4 to 2.8": different reference.
- Tip criterion: as in the approved cut version (median grade 1.00 to between 0.51 and 0.78, four kinds of damage; with
  an estimated tip a demonstration).

**Section 3, challenge 3.10**
- Alarm, organisers' level, "on the organisers' 50 validation scans" (user: must be said in report and HTML): 30 of 40
  found, baseline 2, no false alarm on the 10 undamaged; median delay 51 against 358 lines; kind of damage macro-F1 0.70
  against 0.10 (S; `results/track_a/official_table.json`). No mean delay (a missed change counts to the last line, n is
  40; left out to save the explanation).
- One sentence for our own single level: 31 of 40 in time, 2 alarms on the 10 undamaged scans (S;
  `copilot/detect/README.md` line 80; `results/track_a/d18_val_predictions.csv` gives the same totals 31 / 4 / 5).
- Double tips at the alarm: about one in eight changes nothing in the image (5 of 40, organisers' labels); of the 9
  observable ones on the validation scans the alarm finds 5, the baseline none (organisers' level;
  `official_table.json` per scan; at our own level it is 6 of 9, not used).
- Tip shape, network t13, held-out set (T; `results/track_t/t13_free_shape_heldout.json`): demo scene with new tips 0.9
  to 1.1 nm (1.13 / 0.91 / 1.03 at 48 / 128 / 308 lines after the alarm) against 2.4 for the best possible round tip;
  pyramids never trained 1.8 against 3.0; lopsided side right in 100 %, side and at least half the size in 93 % (128
  lines). Second apex (`results/track_t/t13_on_t10.json`): 35 % against 2 % for the earlier network, 80 % in the demo
  scene. 0.29 s per call on a CPU (brief; source file not located by this session: open). Fixed sentences: confidence
  (0.87 to 0.89, `results/track_t/t13_confidence.txt`) and the further day of training.
- One sentence on the official scans: radius error 7.8 nm against 12.1 for the baseline (20 scans), image error 2.7
  against 3.6 nm (34 scans) (S; `official_table.json`).
- **Changed by the user, against a decision fixed earlier today:** the sentence on the method change at step 5,000 is
  NOT in the report. One sentence on it stays in the README. Reason given in the round: the report quotes held-out
  numbers, scored once after the change.

**Section 4, all tools in one scan**
- Recorded run n24 (T): tuning tool called once before the scan, 25 simulated trial scans on a test patch; 3 to 11 lines
  per second, Ki 4000 to 10000, scan time 176 to 52 s. From the run's `session/tuning.json` (run folder
  `mcp_agent_runs/n24` in the external data folder of PC Nick, read by this session): 25 tried settings; the estimated
  image error goes from 0.133 to 0.189 nm, below the 0.5 nm the agent accepted. So this run is "faster within the
  accepted error", not "at equal error". The "4.2 s" of the brief was not found in that file (open; leave out or source).
- After the alarm at line 211: network's tip 0.90 nm off, delivered tip 7.5 nm off
  (`results/track_b/lopsided_net_6_runs.txt`); image error after the change 2.87 to 1.68 nm with the estimated tip
  removed (truth page of the scene). The agent kept the tip (goal: count the features).
- The report says that the speed can vary inside one line (planner) and that the recorded scene used a constant, tuned
  speed (a tuned constant speed replaces the planner for that scan, `copilot/mcp/README.md`).
- Agent and tip picture: the picture is shown to the operator; the agent gets numbers through `get_status` and decides
  from the live quality estimate and the goal (track B: the agent does not see the network's maps).
- Judgement test: 36 separate runs, 3 goals x 2 kinds of damage x 6 scenes; agent right in at least 30 of 36, fixed
  threshold 24 (T; `results/track_b/judgement_36_runs.txt`).
- Adapter: "complete, untested on hardware".
- Dropped: track B's "1.2 to 2.2 nm" (it is the column "candidate shown" of `results/track_b/tip_gate_t13.txt`, another
  set than the held-out one).

### Sentences fixed word by word in this round

- Speed: "At the error of a constant 4 Hz scan the planner saves 56 to 73 % of the scan time on microstructures, at 8 Hz
  51 to 65 %; our implementation of the rule of Nguyen et al. [1] saves 30 to 55 % and 27 to 51 % (simulated)."
- Agent: "The tip picture is shown to the operator. The agent decides from the live quality estimate and the operator's
  goal, through our general MCP server (seven tools)."
- Recorded run: "Before the recorded scan the agent called the tuning tool once: 25 simulated trial scans on a test
  patch, 3 to 11 lines per second, scan time 176 to 52 s, at an estimated error of 0.19 nm, below the 0.5 nm it accepted.
  The scan then ran at this constant, tuned speed."
- Outlook, four lines:
  1. "Hardware is the next step: the adapter for Nanosurf instruments is complete, untested on hardware. On hardware, a
     model trained on such searches could propose settings from a single scan and save the trial scans."
  2. "Scans of one sample at varied speed and gain would test the score and the tuning on real data; the 40 files share
     nearly the same settings."
  3. "The tip network is strongest on the kinds of scene it was trained on; one network for all sample kinds is the next
     step."
  4. "A tip change shows only where the tip meets structure: on nearly empty samples about half of the changes stay
     unseen."
- The sentences fixed in the brief stay, except the one on step 5,000.

### Figures (four; first draft)

1. Overview strip across the page, new, to be drawn by the supervisor in LaTeX: agent on top, MCP server below, tool
   boxes with a tag for the challenge and a mark where ML is inside: quality score (1.12, no ML); tuning search (1.12, no
   ML; network as start point); speed planner (1.12, rule; network variant, equal); tip alarm (3.10, trained model); tip
   shape (3.10, transformer); report (both, no ML).
2. Alarm against baseline: `results/track_a/official_figure_slide.png`, as it is (its title and footnote are built in).
3. Quality page of one real scan: `results/track_q/report_page_example.png`; beside figure 2, both small.
4. Tip, estimated against true, as the user asked: `results/report_grill/fig_tip_estimated_vs_true.png` (tip error over
   the scan with 0.9 and 7.5 nm, and the tip at the end, estimated beside true). It is the lower strip of the truth page of
   the recorded scene, cut from the committed `video/scenes/h24_net.mp4` at 34.5 s; the whole page is
   `results/report_grill/fig_truth_page_h24_net.png`. Both are video frames (1920 px wide, lossy); track B can render a
   clean page with `python -m copilot.viewer --session <run>/session ... --stills <folder>` if needed. Caption must say
   "one simulated scan; true tip known in simulation only".
The judgement page (`results/track_b/judgement_page.png`) goes to the tour.

### To tour and README (not in the report)

The four Nanosurf groups; guard against smoothed images; lost contact rule; blind reconstruction numbers; older
second-apex numbers (43 %, 81 %, 1 to 4 %); 48 of 48; per-sample tuning values; speed at 16 Hz; "kept the tip in 9 of 17
recordings"; false second peaks 17 %; the held-out table with the rows where a round tip is closer; the sentence on step
5,000 (README); the small table classical against ML (tour).

User's wish for the HTML guide, kept simple (three steps): download one environment file and create the conda
environment; get the repository; one command per demo (1.12: quality page from one Nanosurf `.nhf` file; 3.10: alarm on
the organisers' scans; the agent scene without Claude). The user will not test on a fresh PC now, so nothing may say
"tested on a fresh PC". For the 3.10 jury the guide should say plainly: set `AUBURN_ROOT` to the extracted package (the
folder with `code/` and `data/blind_test/`), run `python -m copilot.detect.blind`; it handles all 50 scans at once and
writes `predictions.csv` (`copilot/detect/README.md`). Known gap: the 1.12 command needs the full environment; a small
CPU environment for it does not exist.

### Findings of this session, sent to the supervisor during the round

- The brief's "27 to 55 %" for the literature rule merged two rates; corrected by the supervisor (commit `cf3b8f1`).
- Double tips "5 or 6 of 9" settled: 5 at the organisers' level, 6 at our own level; the level decides.
- Corrections of the user's picture: the agent never receives the network's tip picture; the recorded scene runs at a
  constant, tuned speed; the settings network is a start point, not a replacement; a comparison with a paper exists only
  for the speed planner.

## Evidence and validation

Read only: the files named above. Counts made by this session from stored files: double tips per level
(`official_table.json`, `d18_val_predictions.csv`), speed-network cells (`s1_test_w1.txt`), tried settings of n24
(`tuning.json`). Not verified by this session: "0.29 s per call", "4.2 s", the organisers' damaged tips row (2.24 /
2.03), the spelling of the authors' names.

## Working state at checkpoint

Branch `main`. New files of this session: this note, `results/report_grill/fig_tip_estimated_vs_true.png`,
`results/report_grill/fig_truth_page_h24_net.png`; changed: `knowledge_base/sessions/index.md`, `knowledge_base/log.md`.
No process running.

## Handoff

`Hack_Supervisor` drafts the report as a LaTeX file from this note. Open points for the users: the full title; the
spelling of the names; sources for "0.29 s" and "4.2 s"; whether README and tour take the new name (publishing round).

## Addendum, 2026-12-17 about 17:20: the user's answers to the open points

- Title: "AI-Lab Copilot: an AFM scan that watches its own tip and image quality" is accepted as the draft title; changes
  later, in the publishing round.
- Authors' names: spelling confirmed ("Tim Seifert and Niclas Tim Przibylla").
- "0.29 s per call" and "4.2 s": the user's words: "They were measured somewhere. We leave them without going into them
  further." Read by this session as: the numbers stay as the brief gives them, no further search for the source file.
- New wish for the 3.10 jury command (for the session that owns `copilot/detect/blind.py` and the guide): besides the CSV
  it should, if suitable, also write a plot or another useful picture. Note of this session: the blind scans carry no
  truth, so a picture there can only show the predictions (for example the alarm score over the lines with the alarm
  line and the named kind per scan); with `--split val` the truth is known and can be drawn beside them. Not built by
  this session.
