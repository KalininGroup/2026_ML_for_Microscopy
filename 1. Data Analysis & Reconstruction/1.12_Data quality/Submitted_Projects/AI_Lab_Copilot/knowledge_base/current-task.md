# Current task

Updated: 2026-12-17T23:15:00+01:00

## State at 23:15 on Thursday 2026-12-17: publishing round answered, final run next
Written by the session `GrillMe_New` (PC Nick); the supervisor's own state may be newer.
- **Done:** the publishing grilling round with the user on PC Nick: 51 questions, all answered but one (the "About" box).
  [Every question with the answer, texts fixed word by word, work list, order of the final run](sessions/2026-12-17-231500-pc-nick-publishing-grill-result.md).
- **Report:** version 011 (`a658cfc`): the 7.8 nm and 2.7 nm come from "an earlier version of the network
  (t3_doubletip.pt)"; the blind-test command uses no network. Nothing else changed. The guide still has the old clause.
- **Changed against the brief:** session links are removed from the commit messages; the authors' e-mail addresses are
  replaced in every commit; Windows user name and recording names stay; the header of `line_level.py` stays; the file
  for other people's material is not called NOTICE; no messages to the organisers.
- **Next concrete action:** freeze; changes in private `main` and in `publish/make_public_copy.py` (lists in the note);
  dry run; first go; push while the public repository is private; tests on PC Nick from a fresh clone on `F:`; second
  go; switch to public, Pages; tag `submission`; the users hand in the two forms (deadline in the notes: Friday 05:59
  German time, not verified).
- **Open:** the "About" box; the three small guide changes; the jury's 3.10 path from a freshly built environment.

## State at 22:30 (superseded by the block above) on Thursday 2026-12-17: HTML guide rebuilt from the change list and reviewed once, publishing round next
Written by the session `GrillMe_New` (PC Nick) before it was cleared, from its own round and the commit history; the
supervisor's own state may be newer.
- **Guide:** `tour/index.html` at `b0b0249`: the [agreed change list](sessions/2026-12-17-210500-pc-nick-guide-grill-change-list.md)
  is in (`c4217fe`), then the user's review round (`38e025b`), a design pass (`bb38181`) and the wording of report version
  010 (`b0b0249`). The page is newer than the list (scene video on agent/2 from `video/scenes/h24_net_v8.mp4`; "six tools,
  seven functions"). Spot check and what was not checked: [handoff](sessions/2026-12-17-223000-pc-nick-grillme-handoff-after-guide-round.md).
- **Report:** version 010 in `results/supervisor/report/` (`698d810`); copy for the guide's button at
  `report/AI-Lab_Copilot_report.pdf`.
- **Next concrete action:** the publishing round (README, repository clean-up, filtered copy), after the second user has
  finished his changes. Start files: `publish/README_public.md`, `publish/public_checklist.md`.
- **Open:** the public repository is still empty (not checked); the README draft is behind the guide (name, author order,
  tool count, a video link to a file outside the repository; last read at 20:00); the scene video of agent/2 must be in the
  public copy.

## State at 21:05 (superseded by the block above) on Thursday 2026-12-17: change list for the HTML guide agreed, next its implementation
Written by the session `GrillMe_New` (PC Nick); the supervisor's own state may be newer.
- **Done:** grilling round on `tour/index.html` with the user on PC Nick. Result:
  [agreed change list, stop by stop](sessions/2026-12-17-210500-pc-nick-guide-grill-change-list.md). The guide becomes the
  project page ("the report told visually, plus a few extras"), named "AI-Lab Copilot", routes in the order agent, 1.12,
  3.10, run it; 23 stops become 21. `tour/index.html` itself is unchanged.
- **Report:** `results/supervisor/report/`, version 008 plus the tuning correction of commit `880c76f` ("at equal true
  image error").
- **Next concrete action:** `Hack_Supervisor` hands the change list to an implementing session; the user reviews the page
  locally; then iteration.
- **Open:** the user has not seen the three new charts and the rebuilt overview figure; two fixes to the violin plot
  (`results/report_grill/fig_tip_error_violin.png`); the publishing round (README still says "Scan co-pilot" and links a
  video file that is not in the repository).

## State at 19:50 (superseded by the block above) on Thursday 2026-12-17: report nearly finished, next the landing page and the HTML guide
Written by the session `GrillMe_New` (PC Nick) before it was cleared; the supervisor's own state may be newer.
- **Report:** `results/supervisor/report/` (version 008, commit `67fc085`), drafted by `Hack_Supervisor` from the
  [agreed outline](sessions/2026-12-17-170000-pc-nick-report-grill-outline.md); the user calls it more or less finished.
- **Next concrete action:** the user starts the GitHub landing page (README) and the HTML guide (tour) from
  `Hack_Supervisor`. What the user asked for there: [handoff](sessions/2026-12-17-195000-pc-nick-grillme-handoff-before-clear.md).
- **Open:** the final name ("AI-Lab Copilot" as draft title, README draft and tour say "Scan co-pilot"), the publishing
  round with its open questions, a plot from the 3.10 jury command.

## State at 21:15 on Wednesday 2026-12-16: consolidation done, development until Thursday 08:00
**Start here:** [supervisor checkpoint of the evening](sessions/2026-12-16-211500-pc-tim-supervisor-consolidation-evening.md)
(all decisions of the users' grilling, results per track, publishing, handoff). Everything below this block is older.

- **No freeze:** development and runs until Thursday 2026-12-17 08:00. Thursday: final recordings by 08:00, video cut by
  11:00, voiceover until 12:00, report and public repository in the afternoon, submission in the evening. One repository,
  two submission forms (3.10 and 1.12).
- **Style (users):** show what works; limits are phrased as findings; nothing negative in the video.
- **3.10:** alarm safe against the organisers' default level, official val table rerun by the supervisor, unchanged;
  organisers' command `python -m copilot.detect.blind` ([guide](../copilot/detect/README.md)).
- **1.12:** texts approved in `results/track_q/writeup_1_12_draft.md`; tuning loop with the score as reward (1.40 / 2.78 /
  2.29 times faster at equal error, rerun by the supervisor); one-file report page; contact rule from recorded signals.
- **Double tip:** physics agreed (maximum rule); network places the second apex where it is observable (t7: 43 %, 81 % at
  5 nm pixels); map route failed the fair test (t10: 2 %); t11 (1 nm view) runs on PC 3 until Thursday 06:30.
- **Agent:** five upgrades built; judgement test 30 / 36 of 36 against 24 to 30 for a fixed rule; recordings `g1_double`,
  `g1_lopsided` on PC Nick; video decisions in session `GrillMe_New` (plan to come as
  `plans/2026-12-17-video-plan.md`).
- **Publishing:** filtered copy with history, [ADR-0004](decisions/0004-public-repo-filtered-copy-with-history.md);
  script `publish/make_public_copy.py`, README draft `publish/README_public.md`; the push is the users'.
- **Next concrete action:** Thursday 06:30 track T's t11 result against track B's gate; by 08:00 the tracks' half-page
  texts and public file lists; the supervisor assembles the first draft of the 2-page report.

## State at 12:50 on Wednesday 2026-12-16 (superseded by the block above)
**Then:** [supervisor handoff before clearing](sessions/2026-12-16-125000-pc-tim-supervisor-before-clear.md)
(initial command for the successor, state of the must-haves, users' decisions, open questions).

- **Final tip alarm:** `copilot/detect/model_v3.npz` (N1, one level 0.8743 in the file), accepted by the users. Official
  table done and rerun by the supervisor (`python -m copilot.detect.submission`: missed 5, premature 4, F1 0.696, radius
  7.83, surface 2.67); organisers' convention 10 missed against the baseline's 38. See [track A](plans/track-a-tip.md).
- **Double tip:** classical finder `copilot/doubletip/` in track B's demo chain (24 of 24); chain complete with
  model_v3, two runs with Claude Code and 40 s videos exist ([track B](plans/track-b-sim-control.md)). Network route (track T): t4 7 %,
  t5 11 %, t6 (autocorrelation channel) running at the handoff; the users want to go on with it.
- **Quality score:** write-up approved by Nick; damage table rerun with model_v3; nothing open.
- **Pause:** the users consolidate the project against the challenge texts of 3.10 and 1.12 with a new supervisor session
  and a grilling session. All tracks were told at 12:47 to start nothing new. Approved but not started: error budget
  panel (three values in nm), line-neighbour warning without effect on the grade.
- **Next concrete action:** the successor answers the users' three open ideas, gives the state against the challenge
  descriptions and award guidelines, then relays the grilling's decisions to the tracks.
- Track T is reachable only through `knowledge_base/messages/supervisor-to-t.md` / `t-to-supervisor.md`.

## Morning briefing, Wednesday 2026-12-16 (supervisor, state 07:10)
Full report with figures: `results/night_report_2026-12-16.html`. Times and details:
[night log](plans/2026-12-16-night-log.md). Plan: [night plan](plans/2026-12-15-night-plan.md).

**Decided by the users 2026-12-16 about 09:00** ([regroup](plans/2026-12-16-morning-regroup.md)): `model_v2.npz` is the main tip alarm,
`model_v1.npz` the backup; work today targets sparse samples; sparse confirmation run on PC Nick: yes; forward/backward
tip-break point goes into the demo. Points 2 and 3 below are thereby answered.

**Decisions waiting for the users, first things first:**
1. ~~Allow the sync on PC Nick~~ Done about 06:40: the user approved it, PC Nick is synced and pushed (`8b9e44b`);
   track B's results are on origin (`results/track_b/c1b_compare.txt`).
2. **Which tip alarm is shown where.** The supervisor did not adopt the retrained alarm (users' rule: it misses more on
   track A's fresh loop scans). Recommendation: stored alarm for the organisers'-rules case; retrained alarm for the
   "own settings" case and the demo, with the sparse-sample loss stated. Pro: false alarms at steady speed 26.0 % -> 5.2 %,
   too early 44 -> 6 of 500, no shown increase in misses on dense samples; raising the stored alarm's level alone is
   worse on both counts. Con: on sparse samples missed 177 -> 233 of 397; the retrained alarm was partly trained on
   our own loop. Numbers are the tracks' own; the adoption tables were rerun by the supervisor from stored scores.
3. **Confirmation run on sparse samples in track B's loop** (1 to 2 h on PC Nick, small new script): recommended only if
   the retrained alarm is chosen in point 2.
4. **Track T** (track's own, synced 06:15): `t1_run1` ended 02:37 (tip-shape error 2.69 nm against 4.88 nm for the fixed
   blunt tip), `t2_dense1` ended about 05:15 (2.21 nm against 5.06 nm). `t3_doubletip` (06:12 to 09:20) evaluated 09:45: double tips
   unchanged (6.3 nm vs nominal 5.9), visible-change error 3.83 nm, radius 8.06 / 13.19 vs 9.88 / 9.47 for 18 nm. Needed from a person from 08:00: the fair evaluation per damage kind
   ([track T](plans/track-t-transformer.md)).
5. Carried over from the grilling, untouched: SimuScan yes or no; forward/backward mid-line tip-break check; what leads
   in the 1.12 write-up and what makes the group order hold; graphite STM data for track Q (inventory of existing graphite scans made 2026-12-16 by session `T_OrchNS` on PC Tim, outside this repo; data and paths stay inside the institute); publishing including
   `copilot/quality/line_level.py`; tags `official-v1` and `night-model-v2` (keep or remove).

**What ran:** track A's retraining chain on PC Tim (22:30 to 00:37, winner model C = `model_v2.npz`, commit `3ee8626`,
tag `night-model-v2`; second retraining rejected); track B's loop test on PC Nick (01:15 to 04:26, model_v2 at 0.88835 and
model_v1 at 0.94185 against the earlier run at 0.886). `model_v1.npz` is unchanged. No job is running on PC Tim or
PC Nick.

## Objective and status
Hackathon project "scan co-pilot" (3.10 with 1.12 fused in). Status: In progress, milestone 0 of the
[milestone plan](plans/2026-12-15-milestone-plan.md). Scope accepted
([ADR-0003](decisions/0003-scan-copilot-scope-and-working-mode.md)); milestone plan approved by the user 2026-12-15
about 14:15; shared interfaces, simulator, samples, viewer, speed planner and agent demo exist (track B).

## Completed and verified
- KB scaffold, skills, root CLAUDE.md; link check passed 2026-12-11T16:07:22+01:00.
- Git repo pushed to `origin` 2026-12-11.
- Conda env `microhack` created on PC 1; imports of numpy, scipy, matplotlib checked.
- PC 2 onboarded 2026-12-14: env created from `environment.yml`; numpy, scipy, matplotlib, numba, sidpy, Pyro5,
  DTMicroscope import; BLAS and matplotlib draw pass under `conda run -n microhack`.
- AFM twin runs on both PCs. PC 2, 2026-12-14: all code cells of `scratches/DTM_Test.ipynb` passed headless, in
  server and in-process mode. Twin probed for training-data use:
  [digital twins 2026](concepts/digital-twins-2026.md).
- **PC 2 ready (full check 2026-12-15, all under `conda run -n microhack`):** env matches `environment.yml`
  (`cryptography` 51.0.1 present, DTMicroscope at `17245ba`); imports, BLAS, matplotlib draw, numba parallel, AES-GCM
  pass; `scripts/dt_feedback.py` self-checks pass; `scratches/DTM_Test.ipynb` headless in-process and against
  `scripts/dt_server.py` (15 cells, 13 figures each); `scratches/dtm_probe.py` runs. Auburn zip downloaded (size and
  SHA-256 match), `scripts/auburn_fast.py` bit-identical, emulator tests 93/94 (same POSIX-only failure as PC 1),
  `scratches/Auburn_Tour.ipynb` headless (16 cells, 15 figures), `scratches/qexp_3_10_vs_1_12.py` runs.
  Details: [Auburn notes](concepts/auburn-tip-emulator.md), [session](sessions/2026-12-15-090230-pc2-full-check.md).
- Research filed (unverified secondary summaries): [sources](sources/index.md).
- PC 1, 2026-12-14: 62 challenges filed; other twins surveyed; Auburn 3.10 emulator run, sped up and toured
  ([notes](concepts/auburn-tip-emulator.md)); decision guide 3.10 + 1.12 written (now superseded).
- PC 2, 2026-12-15, grilling session: every scope decision accepted by the user question by question
  ([overview](plans/2026-12-15-scan-copilot-overview.md)); Auburn spec read in full; open data and BTR code
  surveyed ([page](concepts/open-spm-data-and-btr-code.md), second-hand).
- PC 1, 2026-12-15 about 13:05: simulator v2 started, `scripts/dt_feedback.py` kept unchanged as v1 test bench and
  backup. `scripts/afm_loop.py`: noise environment (white sensor, 1/f, vibration) added before the controller, PI
  or PID with derivative filter and anti-windup; matches v1 piezo PI to 1 pm with noise off. `scripts/auburn_pid.py`:
  PI hook on Auburn `twin._parachute` behind a flag; flag off is bit-identical. Both self-checks pass (PC 1). Known
  issues per the [critique](plans/2026-12-15-overview-critique.md) (Simulator): pure-Python speed, no saturation or
  contact loss, auburn_pid update is incremental (type-2), per-line noise timing. Research filed:
  [quality score and noise](concepts/quality-score-noise-research.md); 9-critic review of the overview filed:
  [critique](plans/2026-12-15-overview-critique.md). Prior work per topic: [prior work](concepts/prior-work.md).

- PC 2, 2026-12-15 about 14:00-14:25: user decided on the critique (overview section "Amendments after the
  critique"). `scripts/afm_sim.py` written by a subagent: one numba feedback loop with saturation, carried state,
  global clock, noise at the right entry points, per-pixel speed, height and error channels for trace and retrace;
  self-check rerun by the coordinating session ("all checks passed", 9 s); official Auburn output still
  bit-identical. `scripts/villarrubia.py` and `scripts/auburn_pid.py` self-checks pass on PC 2. Novelty claims and
  silicon numbers re-checked against primary sources: [re-check](concepts/novelty-claims-recheck.md). Blind-test CSV
  columns confirmed from `code/evaluation/blind_submit.py` (no tip or surface columns).
- PC Tim, 2026-12-15 afternoon, track A: P0.4, P0.5, A1, A3 done; A2 tip-event detector runs through the official
  harness with the replay audit passed. Official val: 13 of 40 damaged scans missed, latency median 63 lines,
  macro-F1 0.642 (baseline 38, 358, 0.10), committed and pushed. Next for track A, agreed by the user: a graded
  information weight in place of the structure gate, then the alarm level. State and numbers:
  [track A](plans/track-a-tip.md); handoff: [session](sessions/2026-12-15-180221-pc-tim-track-a-handoff-before-clear.md).
- PC 3, 2026-12-15 afternoon, track T: PC set up, PyTorch 2.15.0 (conda-forge CUDA build) verified and in
  `environment.yml` (P0.3). T1: `copilot/learned/` built, 129,600 training windows, overnight run `t1_run1` started
  17:37 (ends about 01:00). T2 part 1: repeatable CPU inference; network as official detector passed the replay
  audit; val with an early snapshot: 26 of 40 missed, macro-F1 0.339. State: [track T](plans/track-t-transformer.md);
  handoff: [session](sessions/2026-12-15-184016-pc3-track-t-setup-t1-t2.md). Evening: fair evaluation on
  visible changes (network 6.9 nm vs nominal 10.2), dense tip model better at equal training, second overnight run
  `t2_dense1`; [session](sessions/2026-12-15-214500-pc3-track-t-fair-eval-dense.md). Night 2026-12-15/16: both runs done;
  dense model cuts the visible-change tip error to 4.0 nm (nominal 10.2), double tips not learned, radius beats the
  18 nm bar on tune only; `t3_doubletip` until 09:50: [morning report](plans/2026-12-16-track-t-morning-report.md),
  [session](sessions/2026-12-16-090100-pc3-track-t-before-clear.md).
- PC Tim, 2026-12-15 evening, track A: graded information weight probed, not built; three more probes (irreversible
  damage, object following, next-line surprise). Only the next-line "vanish" signal pays, as a separate
  catastrophic-event detector; removing the gate is a plain gain. Proposal awaits the user:
  [session](sessions/2026-12-15-183645-pc-tim-track-a-probes-handoff.md).
- PC Nick, 2026-12-15, track B: P0.1, B1, B1w, B2, C1, M1, V1 done. Speed planner: about half the scan time at equal error
  on structured samples, none saved on rough silicon (simulation). Stored detector on our loop: 26 % false alarms (official
  output 5.8 %), 34 % with the planner at fixed line time. Claude Code ran the demo.
  [Track B](plans/track-b-sim-control.md); handoff: [session](sessions/2026-12-15-231500-pc-nick-track-b-handover.md).

## Active plan and relevant knowledge
**[Milestone plan](plans/2026-12-15-milestone-plan.md)** (working document),
[scan co-pilot overview](plans/2026-12-15-scan-copilot-overview.md) (scope reference),
[project setup plan](plans/2026-12-11-project-setup.md), [project overview](project-overview.md),
[Auburn tip emulator](concepts/auburn-tip-emulator.md),
[gotchas](gotchas.md), [patterns](patterns.md).

## Open questions and blockers
- Work is organised in tracks with one orchestrating session each, named after the track; people move between
  tracks; both look after PC 3 (user, 2026-12-15). Track pages: [A](plans/track-a-tip.md),
  [B](plans/track-b-sim-control.md), [Q](plans/track-q-quality.md), [T](plans/track-t-transformer.md).
- Machine names since 2026-12-15: PC Tim (was "PC 1"), PC Nick (was "PC 2"), PC 3. Entries
  above this date keep the old numbers. Suggested homes: track A on PC Tim, tracks B and Q on PC Nick, track T on
  PC 3; session names like `Tim-A-Tip`, `Nick-B-Sim`, `Nick-Q-Quality`, `PC3-T-Transformer`.
- Accepted by the user 2026-12-15: a small WaveMode-like feedback option in the simulator (track B, package B1w).
- Nanosurf 1.12 data arrived 2026-12-15: 40 `.nhf` files, 861 MB, on PC 2 outside the repo (path in PC 2's
  `CLAUDE.local.md`). An Opus subagent on PC 2 is exploring it; a research subagent is checking why FRC was found
  problematic on AFM, alternatives, and how the 2025 speed paper varies the speed. Both reported and are filed:
  [dataset](concepts/nanosurf-roughness-silicon-dataset.md), [re-check, follow-up](concepts/novelty-claims-recheck.md).
- Blind-test package: the challenge text has no download link; ask the organiser.
- A shared network drive is available for models, overnight results and data copies (user, 2026-12-15).
- PyTorch: the conda-forge CUDA build is verified on PC 3 and listed in `environment.yml` (2026-12-15); on PC Nick
  it is installed and `scratches/torch_check.py` passes; PC Tim: see [gotchas](gotchas.md).
- Open in the overview: who takes which half of the work; real data (Nanosurf images first, then own silicon
  scans; flat silicon only shows the noise part); blind-test zip not downloaded.
- Naio hardware and new measurements: optional, only for a clear benefit (user, 2026-12-15).
- University cluster: not used, down for maintenance ([notes](concepts/university-cluster.md)).
- Open-submission rule: decided 2026-12-14, separate public repo generated from an allowlist
  ([ADR-0001](decisions/0001-public-repo-generated-from-allowlist.md), [git-publish](workflows/git-publish.md)).
  Nothing is on the allowlist yet.
- Auburn 3.10 emulator explored 2026-12-14 (PC 1): runs in `microhack`, ground truth recoverable, numba speed-ups
  (`scripts/auburn_fast.py`), tour `scratches/Auburn_Tour.ipynb`; baseline misses 38/40 ([notes](concepts/auburn-tip-emulator.md)).
  Runs on PC 2 since 2026-12-15 (emulator found through `AUBURN_ROOT`, see [patterns](patterns.md)).

## Next concrete action
1. Users, 08:00: points 1 to 4 of the morning briefing at the top of this page.
2. Track A (PC Tim): done: final alarm `model_v3.npz`, one level 0.8743, official table complete. Next: feature table in the code
   (critic H4) ([track A](plans/track-a-tip.md)).
3. Track B (PC Nick): recordings `g2_double`, `g1_lopsided/video_2`; Thursday 06:30 gate for the new network tip shape (`results/track_b/tip_gate.py`), final recordings by 08:00
   ([track B](plans/track-b-sim-control.md)).
4. Track Q: 1.12 text, page and contact rule done; report draft corrected. Cut version of the 1.12 text (322 words) and reward sentence ("1.4 to 2.8") approved. `line_level.py`: the clearance was decided later; it is now fully cleared (2026-12-17).
   ([track Q](plans/track-q-quality.md), "Handoff: start here").
5. Track T (PC 3): radius, live tip maps and track A's hook delivered; double tips: cause found, plan OKed by the supervisor, decision by 18:00. Start prompt at the top of [track T](plans/track-t-transformer.md); [messages](messages/t-to-supervisor.md).
6. Person: question to the organiser for the blind-test package (P0.6).

## Working state
- Repository / branch: `main`, pushed to `origin`; see `git log` for HEAD.
- Uncommitted work: none expected. PC 2 pushed 2026-12-15 about 14:30: `scripts/afm_sim.py`, the milestone plan, ADR-0003, the
  re-check and dataset pages, overview amendments, index and handoff updates. Check `git status`.
- `environment.yml` lists PyTorch since 2026-12-15 (installed on PC 3 and PC Nick).
- Tests: self-checks (`__main__`) in `scripts/dt_feedback.py`, `scripts/auburn_fast.py`, `scripts/afm_loop.py`, `scripts/auburn_pid.py`, `scripts/villarrubia.py`;
  first two pass on both PCs, last three on PC 1 only (2026-12-15).
- Running processes (2026-12-16 04:45): none on PC Tim and PC Nick; PC 3: none (`t3_doubletip` ended 09:20, checked 09:45).
- Per-PC paths (interpreter, DTMicroscope clone, Auburn emulator): untracked `CLAUDE.local.md`.

## Latest checkpoint
[sessions/2026-12-16-044500-pc-tim-supervisor-night.md](sessions/2026-12-16-044500-pc-tim-supervisor-night.md) (supervisor, PC Tim, night); before that:
[sessions/2026-12-16-104436-pc3-track-t-double-tip-diagnosis.md](sessions/2026-12-16-104436-pc3-track-t-double-tip-diagnosis.md)
(track T, PC 3, double-tip diagnosis, handoff); track A's latest: [sessions/2026-12-15-183645-pc-tim-track-a-probes-handoff.md](sessions/2026-12-15-183645-pc-tim-track-a-probes-handoff.md);
track Q's latest: [sessions/2026-12-16-213800-pc-nick-track-q-report-check.md](sessions/2026-12-16-213800-pc-nick-track-q-report-check.md);
track B's latest: [sessions/2026-12-17-065800-pc-nick-track-b-network-scenes.md](sessions/2026-12-17-065800-pc-nick-track-b-network-scenes.md)
