# Session: PC Tim, supervisor: consolidation against 3.10 and 1.12, decisions of the afternoon and evening

- Checkpoint: 2026-12-16T21:15:00+01:00
- Tool: Claude Code, session `Hack_Supervisor` on PC Tim (started about 12:50 after a clear)
- Task / plan: [milestone plan](../plans/2026-12-15-milestone-plan.md); predecessor's handoff:
  [before clear](2026-12-16-125000-pc-tim-supervisor-before-clear.md)

Numbers are the tracks' own unless marked "rerun by supervisor".

## Outcome

The users consolidated the project against the challenge texts in a grilling session run by the supervisor (questions
Q1 to Q58). There was **no science freeze**: development ran on and continues until Thursday 2026-12-17 08:00. All
must-haves for the results exist; report, video and public repository are prepared but not assembled.

## Decisions (users, 2026-12-16 afternoon and evening)

**Schedule (Q25, Q28):** runs may finish until Thursday 08:00. Thursday: final recordings by 08:00, video cut by 11:00,
voiceover until 12:00 (one user leaves at 12:00 sharp), report and public repository in the afternoon, submission in the
evening. Organisers' answer on Slack (users): ONE repository, TWO submission forms (3.10 and 1.12), so the public README has
two marked parts.

**Style for video and report:** show what works and what it gives the user. No negative results and no comparisons that
make ours look bad in the video. A limit is turned into a finding by phrasing (the users' model: "about one double tip in
eight changes nothing in the image, by the organisers' own labels; our alarm finds ... of the observable ones"). The
supervisor's proposed thread "observability" was rejected as a frame for negative results.

**3.10:** the hidden 50 scans stay with the organisers; no message to them. The alarm is now safe against the organisers'
default level: `SubmissionDetector` rescales its score so that their `--tau 0.5` is our level; official val table
**rerun by supervisor** after that change: FAR 0.20, missed 5, premature 4, latency 22.5 / 135.7, F1 0.696, radius 7.832,
surface 2.671, unchanged. One command for the organisers: `python -m copilot.detect.blind`
(`copilot/detect/README.md`, track A, tested from a clean clone; CPU env file `copilot/detect/environment-cpu.yml`).
Their blind CSV has no radius or surface column: the tip network plays no part in the hidden grading. The kind test with
the network's second-apex answer was dropped (Q44: at most one val scan to gain). Tags `official-v1`, `night-model-v2` stay.

**Double tip, physics agreed (Q20):** AFM image = maximum over the apexes (organisers' spec and code,
`tips.py:178-181`, `twin.py:98-101`); a separate ghost copy only where objects are narrower than the apex distance and
taller than the height difference. Organisers' range: distance 5 to 40 nm, second apex 0 to 3 nm lower. Of their 30
double-tip training scans, by eye: separate copy 4, wider or elongated 8 (+2 unverified), edge doubled 4, holes shrink 5,
nothing 6, unclear 1 (figures and tables: `results/supervisor/double_tip_organisers_examples.*`,
`double_tip_organisers_other_cases.*`). The organisers' labels mark 4 of 30 train and 1 of 10 val double tips as never
observable (`first_observable_line = -1`); their scoring still counts them as misses (`metrics.py` reads only
`onset_line`; subagent's reading, not rerun).

**Double tip, network (track T):** t7, trained and tested only on separable cases: 43 % of real unseen windows placed
within 5 nm (81 % at 5 nm pixels, 6 % at 1 nm), height difference to 0.38 nm; this confirmed the users' hypothesis that
the training data was the cause of the earlier failures (t4 to t6: 7 to 12 %). t9 (all scenes, with a "no second apex"
class): false finds 1 to 4 %, placement 33 %; t7 stays the placement number. t10, the map route the users asked to
revisit (second lobe in the map target only where observable; ran on PC Tim 17:39 to about 20:40, 100,000 steps): a lobe
drawn in 56 % of separable windows but within 5 nm in 2 % (read by the supervisor from `t10.out`;
`results/track_t/t10_map.json`): the separate shift output is justified. The 1 nm limit: placement falls from about
80 % to about 10 % where the shift exceeds about 8 px (tokens are 4 x 16 px); binning a finished 1 nm scan did not help.
t11 (view built for 1 nm, the users' choice H1) runs on PC 3 until Thursday 06:30; at step 15,000: 23 to 24 % at
1 nm, demo scene shift right 0 of 12, fresh tip called double 9 of 12. `LiveSecondApex` is delivered
(`copilot/learned/second_apex.py`, weights `copilot/learned/models/second_apex.pt` committed with the users' OK); the
panel in the demo stays off unless track B's gate is met (blunt and fresh tip wrongly present in at most 1 of 48 each).
Track B found that the GPU and the CPU give different maps (up to 1.2 nm) through PyTorch's transformer fast path;
`torch.backends.mha.set_fastpath_enabled(False)` removes it; track T is to check its GPU evaluations.

**1.12 (track Q):** approved texts in `results/track_q/writeup_1_12_draft.md`. New: tip-degradation paragraph (alarm in
48 of 48 with model_v3, none in 48 fresh; grade 0.35 to 0.41); reward for optimisation: loop
`copilot/quality/tune_settings.py`, accepted numbers on unused seeds 901 to 908: same error, 1.40 / 2.78 / 2.29 times
faster on silicon / microstructure / spikes (**rerun by supervisor**: text report and CSV identical); accepted claim
wording (Q27); the plain trace/retrace difference steers as well from a good start, the score's advantage is a bad start
on silicon. Lost contact from recorded signals with a test strip matched to the scanner's resonance: 2 % missed on
silicon across 90 simulated scanners against 17 % with a fixed strip; `optimise()` and the accepted numbers unchanged.
One command for one Nanosurf file: `python -I copilot/quality/report_page.py scan.nhf`; page design after a design brief
(`results/supervisor/report_page_design_brief.md`), final form: image, cut-out, one-bump sketch with typical height, noise,
feedback lag, smallest reliable detail in lateral nm (noise and feedback together; example 15 nm), "No sign of a blunt
tip" (bound from morphological opening, at most 40 nm on all 40 files). Corrected scale paragraph (the first version's
"wide bumps are tall" was wrong for these samples). Limits sentence on double tips: postponed until development closes.

**Agent and MCP server (track B, Q19):** all five upgrades built: tuning tool, report tool, judgement at the alarm,
rescan as evidence (`copilot/mcp/evidence.py`, `Tim-SimuScan`), Nanosurf adapter (`copilot/mcp/nanosurf_world.py`).
Judgement test, 36 Claude Code runs: 30 of 36 strict, 36 of 36 lenient (reading chosen after the runs); a fixed rule 24
to 30 of 36; scenes taken from those where the second tip is found before the decision (10 of 12). Recordings on PC
Nick: `g1_double`, `g1_lopsided` (3D tip; lopsided shape from blind reconstruction, not from the network). No scripting access on our instrument; the Naio software on PC Tim has no Scripting Interface option; wording
everywhere: "complete, untested on hardware". Approved voice-track sentence: in the grilling brief to `GrillMe_New`.
Error budget panel and line warning are built (Q5 reversed by the users).

**Publishing (Q40, Q45, ADR-0004 accepted, replaces ADR-0001):** the public repository is a filtered copy WITH history,
made by `publish/make_public_copy.py` into a folder outside this repo; this repo is never rewritten. Stripped: the Miro
challenge exports (share links with tokens), the cluster note, both private briefs and summaries and every mention of the
two private projects, the third person's name (replaced by "PC 3"), `scratches/Auburn_Tour.ipynb`, the university logo,
a Windows user name in five JSON files, the old "do not publish" header of `line_level.py` (file cleared by the users).
MIT licence, "Tim Seifert, Niclas Tim Przibylla". README draft with two parts: `publish/README_public.md`; checklist:
`publish/public_checklist.md`. The push is the users'.

## Evidence and validation

- Rerun by supervisor on PC Tim: `copilot.detect.submission` (table above); `results/track_q/tune_report.py 901 8`
  (identical text and CSV; the figure step crashed with the known PC Tim matplotlib error because the env was not
  activated); self-checks after merges: `copilot.tracker.tracker`, `copilot.e2e`, `copilot.doubletip.doubletip`,
  `copilot.mcp.nanosurf_world`, `copilot.mcp.evidence`: all passed.
- Not rerun: everything on the Nanosurf files (PC Nick only), track T's runs, track B's recordings and judgement test,
  the publishing dry runs.

## Working state at checkpoint

- `main` = origin at the time of writing; untracked on PC Tim: `t10.out` (log, stays out).
- Running: t11 on PC 3 until Thursday 06:30. Nothing heavy on PC Tim or PC Nick.
- Sessions: `Nick-B-Sim_Continue3`, `Nick-Quality_Continue3`, `GrillMe_New` (video grilling, briefed 21:15),
  `ToBeAnounced` (idle, offered to track T) on PC Nick; `Tim-SimuScan` on PC Tim; track T through
  `knowledge_base/messages/`. `Tim-A-Tip` was closed in the evening.

## Handoff

1. Thursday 06:30: track T's t11 result and track B's gate decide whether the second-apex panel is on for the recording.
2. By 08:00: half-page texts and public file lists of all tracks (A: `results/track_a/writeup_3_10_draft.md`; Q:
   `results/track_q/writeup_1_12_draft.md`; B: `knowledge_base/plans/track-b-report-text.md`; T: outstanding).
3. Video decisions come from `GrillMe_New` (plan to be saved as `knowledge_base/plans/2026-12-17-video-plan.md`).
4. Supervisor: first assembled draft of the 2-page report for the users; open sentence for the 3.10 text: observable
   double tips found by the alarm (track A's session is closed; fill from its table).
5. Open with the users: `CLAUDE.md` line on publishing; whether the demo's tuning switches to the matched contact rule;
   the double-tip limits sentence (Q23); README polish before the final copy run.
