# Session: GrillMe_New handoff before clearing (report round done, next: landing page and HTML guide)

- Checkpoint: 2026-12-17T19:50:00+01:00
- Tool: Claude Code (session `GrillMe_New`, PC Nick)
- Task / plan: [brief for the report grilling round](../plans/2026-12-17-report-grill-brief.md); result:
  [agreed outline](2026-12-17-170000-pc-nick-report-grill-outline.md)

## Outcome

- **Done:** the report grilling round with the user on PC Nick (understanding and decisions). The agreed outline, the
  numbers with source files, the fixed sentences and the user's later answers are in the
  [outline note](2026-12-17-170000-pc-nick-report-grill-outline.md) (with its addendum).
- **Done:** pictures for the report in `results/report_grill/`: the tip figure cut from the scene video, and
  `pictograms/` (ten transparent PNG files of the video's figures and tool symbols, export script, MCP logo credit).
- **Not done by this session, and not started:** the GitHub landing page (README) and the HTML guide (tour). The user
  starts this step from `Hack_Supervisor`. The publishing grilling round (14 open questions of the session `Publish`) has
  not taken place.
- The report itself is the supervisor's: `results/supervisor/report/` (version 008 at this checkpoint, commit `67fc085`).
  This session did not read it. The user calls it more or less finished; small changes may follow.

## Decisions and findings

What the user said in the round that matters for the landing page and the HTML guide (details and sources in the outline
note):

- **Order and message:** agent first, then challenge 1.12, then 3.10, as in the video. Say that the tools are separate
  and that each runs without the agent.
- **Alarm result** goes into report and HTML with the words "on the organisers' 50 validation scans": 30 of 40 found,
  baseline 2. The two alarm levels (30 and 31 of 40) must be kept apart wherever both appear.
- **HTML guide, kept simple, three steps:** download one environment file and create the conda environment; get the
  repository; one command per demo (1.12: quality page from one Nanosurf `.nhf` file; 3.10: alarm on the organisers'
  scans; the agent scene without Claude). The user called running on another PC a major evaluation criterion, and did
  not want a fresh-PC test now: nothing may say "tested on a fresh PC".
- **3.10 jury:** say plainly how to run all 50 blind scans at once (`AUBURN_ROOT` = the extracted package, then
  `python -m copilot.detect.blind`, writes `predictions.csv`; guide `copilot/detect/README.md`). Wish: besides the CSV the
  command should, if suitable, also write a plot or another useful picture (not built; on blind scans a picture can only
  show predictions, with `--split val` also the truth).
- **Known gap:** the 1.12 command needs the full environment; no small CPU environment exists for it.
- **Classical beside ML:** a small table in the HTML tour (the report has only the two fixed sentences). Never set the
  q1 number (2.14) beside track Q's "1.4 to 2.8".
- **Speed planner:** both rates with the reference to Nguyen et al., Actuators 14(6):262 (2025), worded "our
  implementation of the rule"; the reference also in the HTML.
- **README keeps** one sentence on the method change at step 5,000 of the tip network's training (taken out of the
  report by the user), and the held-out table with the rows where a round tip is closer.
- **Moved from the report to tour and README:** list in the outline note, section "To tour and README".
- **Wordings to keep true:** the agent does not see the network's tip picture (it is for the operator; the agent
  decides from the quality estimate and the goal); the recorded scene ran at a constant, tuned speed, while the planner
  that varies the speed inside a line is a separate, simulated result; in the recorded run the estimated error rose from
  0.13 to 0.19 nm (below the accepted 0.5 nm), so not "at equal error"; adapter "complete, untested on hardware"; real
  data: "tip error unknown".
- **Name:** draft title "AI-Lab Copilot: an AFM scan that watches its own tip and image quality". `publish/README_public.md`
  and `tour/index.html` still say "Scan co-pilot"; the user wants to settle the name in the publishing round.
- **Affiliation:** "Institute of Applied Physics, AG Schlickum, TU Braunschweig, Germany"; authors Tim Seifert and Niclas
  Tim Przibylla (spelling confirmed).
- **Credits:** MCP logo line in `results/report_grill/pictograms/MCP_LOGO_CREDIT.txt` (same as `publish/public_checklist.md`).

## Evidence and validation

Nothing was rerun and no result file was edited by this session. Counts made from stored files are listed in the outline
note. The pictogram export was run and checked on PC Nick (all ten PNG files RGBA, outer pixel line transparent).
Not verified: whether the last three messages to `Hack_Supervisor` were delivered (the route gives no confirmation);
their content is in the outline note and in this note.

## Working state at checkpoint

Branch `main`, in step with `origin` at `67fc085` before this checkpoint's commit. Untracked on PC Nick, not this
session's: `copilot/learned/models/t13b_free_shape.pt` (weights that are not to be published) and six pictures in
`video/sketches/`. No process of this session is running. Temporary helper scripts were kept in the session's scratch
folder only.

## Handoff

Next concrete action: the user starts the landing page (README) and the HTML guide from `Hack_Supervisor`; start files
are `publish/README_public.md`, `publish/public_checklist.md`, `tour/index.html` and the outline note. Open for the
users: the final name, the publishing questions, and the wish for a plot from the 3.10 jury command. This session can
be cleared.
