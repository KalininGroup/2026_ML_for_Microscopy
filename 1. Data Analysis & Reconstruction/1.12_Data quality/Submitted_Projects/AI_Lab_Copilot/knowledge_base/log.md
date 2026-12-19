# Log

Append-only, oldest first. Entry format:
`## [ISO-TIMESTAMP] operation | title` followed by a short linked entry.

## [2026-12-11T16:07:22+01:00] checkpoint | KB bootstrap, git setup, research
Snapshot: [session](sessions/2026-12-11-160722-bootstrap-and-research.md). New: sources (4), setup plan, gotchas (2).

## [2026-12-11T16:17:33+01:00] setup | conda env and first push
Env `microhack` created from `environment.yml`; user set Naio hardware use as optional. Updated [plan](plans/2026-12-11-project-setup.md), [patterns](patterns.md), [current task](current-task.md).

## [2026-12-14T08:53:03+01:00] checkpoint | env, first push, handoff
Snapshot: [session](sessions/2026-12-14-085303-env-push-handoff.md). Added root `README.md` (new-PC setup, daily loop).

## [2026-12-14T09:57:58+01:00] ingest | Mic-hackathon 2024 paper (arXiv:2506.08423)
[Summary](sources/2026-12-14-mic-hackathon-2024-paper.md): 2024 rubric (0-5 on innovation, technical execution, difficulty, teamwork, presentation), winners, deliverables. Setup plan row 8 marked done.

## [2026-12-14T10:06:16+01:00] ingest | 2026 digital twins + DTMicroscope test run
New [concept page](concepts/digital-twins-2026.md); AFM twin run locally (throwaway venv). Judging section and 2026 timeline added to [project overview](project-overview.md); Windows server gotcha in [gotchas](gotchas.md).

## [2026-12-14T10:54:50+01:00] setup | git-sync skill, DTMicroscope tour notebook
New [git-sync workflow](workflows/git-sync.md) + `.gitattributes` union merge for log and index files. Tour notebook `scratches/DTM_Test.ipynb`. Env-activation crash recorded in [gotchas](gotchas.md).

## [2026-12-14T11:18:29+01:00] fix | DTMicroscope real_PID slowness
Pure-Python PI loop in upstream `PI_trace` (10-21 s per scan). `scripts/dt_server.py` patches in a numba version (0.5 s, identical output). See [digital twins 2026](concepts/digital-twins-2026.md).

## [2026-12-14T11:21:51+01:00] setup | PC 2 onboarding
Env `microhack` created on PC 2 from `environment.yml`; untracked `CLAUDE.local.md` written. Non-activated BLAS crash reproduced on PC 2: [gotchas](gotchas.md). [Setup plan](plans/2026-12-11-project-setup.md) rows 6 and 7 done; [current task](current-task.md) updated.

## [2026-12-14T11:29:44+01:00] finding | DTMicroscope twin probed for training-data use
New section "Using the twin for training data" in [digital twins 2026](concepts/digital-twins-2026.md): server not needed, speed figures, data inventory, z-offset label leaks. Two RMSE claims on that page corrected. Evidence: `scratches/dtm_probe.py`.

## [2026-12-14T12:36:45+01:00] update | DTMicroscope in-process mode
Tour notebook `scratches/DTM_Test.ipynb` got a `USE_SERVER` flag (default in-process). Both modes tested, identical figures; in-process about 4x faster after setup. See [digital twins 2026](concepts/digital-twins-2026.md).

## [2026-12-14T12:54:10+01:00] update | DTMicroscope feedback resampling
Found Fourier-resampling ringing in upstream `real_PI`; added `scripts/dt_feedback.py` (linear upsampling, per-pixel averaging, variable tip speed). Small effect on the sample dataset. See [digital twins 2026](concepts/digital-twins-2026.md).

## [2026-12-14T13:01:22+01:00] update | DTMicroscope Z-piezo model
Added a second-order Z-piezo model with a real-time PI controller to `scripts/dt_feedback.py`. Raising the clock alone just strengthens upstream's per-sample gains, and upstream's loop is stable only because of its surface clamp. Routh limit Ki < 2 zeta w0 reproduced. See [digital twins 2026](concepts/digital-twins-2026.md).

## [2026-12-14T13:13:42+01:00] setup | PC 2 sample data on D:, notebook path list
DTMicroscope cloned outside the repo on PC 2; `scratches/DTM_Test.ipynb` now picks the clone from a per-PC `_candidates` list and its double-tip text is corrected. Convention in [patterns](patterns.md); `.h5` modified-on-open note in [digital twins 2026](concepts/digital-twins-2026.md).

## [2026-12-14T13:56:29+01:00] update | DTMicroscope noise options
Added loop (detector) noise, Z-sensor noise, 1/f noise, x/y/z drift and line jumps to `scripts/dt_feedback.py`, all off by default and seedable. The twin itself has no noise. See [digital twins 2026](concepts/digital-twins-2026.md).

## [2026-12-14T13:58:28+01:00] decision | Public submission repo via allowlist
User decision: public repo generated from cleared paths, never revealing this repo. [ADR-0001](decisions/0001-public-repo-generated-from-allowlist.md), new workflow [git-publish](workflows/git-publish.md), `publish/` (allowlist, denylist, notebook stripper).

## [2026-12-14T14:25:14+01:00] checkpoint | PC 2 onboarding, twin probed
Snapshot: [session](sessions/2026-12-14-142514-pc2-onboarding-twin-probe.md). Changed: [current task](current-task.md), [digital twins 2026](concepts/digital-twins-2026.md) (base-scan provenance), [project overview](project-overview.md) (site re-read), [plans](plans/index.md).

## [2026-12-14T14:27:35+01:00] update | Physical tip model, synthetic-data use, speed demo
`scripts/dt_feedback.py` imports without DTMicroscope and gains `tip_dilate` (sphere-capped cone in metres). Tour notebook 5e shows variable scan speed on the TU Braunschweig logo. See [digital twins 2026](concepts/digital-twins-2026.md).

## [2026-12-14T14:31:38+01:00] update | Variable scan speed map and retrace
`pid_scan` takes a 2D speed map and `trace="backward"`; tour notebook 5e shows a diagonal 1x -> 20x speed ramp on the logo, trace and retrace. See [digital twins 2026](concepts/digital-twins-2026.md).

## [2026-12-14T14:49:32+01:00] update | Scan speed rising in time for trace + retrace
`dt_feedback.time_ramp_speeds` builds forward/backward speed maps for a joint scan with linearly rising speed; tour notebook 5e uses it. See [digital twins 2026](concepts/digital-twins-2026.md).

## [2026-12-14T14:59:05+01:00] sync | Merge with PC 2: tour notebook
Resolved `scratches/DTM_Test.ipynb` by cells: PC 2 setup cell (per-PC clone path list) and double-tip text, plus PC 1 section 5e; outputs dropped; headless run ok (13 figures). Log re-sorted by timestamp; twin page cross-links the noise options.

## [2026-12-14T15:30:00+01:00] ingest | Hackathon 3 challenges
Miro CSV export filed in `raw/` (CSV + generated full-text Markdown); summary and user shortlist
(1.12, 1.20, 1.23, 2.10, 3.1, 3.8, 3.10) in [challenges](sources/2026-12-14-hackathon-challenges.md).

## [2026-12-14T16:30:00+01:00] explore | Auburn 3.10 emulator
Zip downloaded (hash ok) to `../HackathonNSF_ext/auburn/`; runs in `microhack` (+`cryptography`); scans reproducible
from labels; numba drop-ins `scripts/auburn_fast.py` (bit-identical, 3-30x); tour `scratches/Auburn_Tour.ipynb`.
[Auburn tip emulator](concepts/auburn-tip-emulator.md). Also filed the twin survey in [digital twins 2026](concepts/digital-twins-2026.md).

## [2026-12-14T17:00:00+01:00] decision-input | 3.10 + 1.12 decision guide
Subagent experiment (192 emulator scans): generic quality metrics barely separate degraded from clean (AUROC 0.53-0.64
pooled), double tips invisible, 1.12 SharePoint needs sign-in. [Guide](plans/2026-12-14-decision-guide-3-10-1-12.md).

## [2026-12-15T08:37:08+01:00] checkpoint | Challenges, Auburn emulator, decision guide
Snapshot: [session](sessions/2026-12-15-083708-challenges-auburn-decision-guide.md). Changed: [current task](current-task.md).

## [2026-12-15T08:52:49+01:00] decision | Topic 3.10 + 1.12
User chose 3.10 main, 1.12 side; own Nanosurf AFM + STM silicon data exist. [ADR-0002](decisions/0002-topic-3-10-main-1-12-side.md).

## [2026-12-15T09:02:30+01:00] checkpoint | PC 2 ready: env, twin and Auburn emulator verified
Snapshot: [session](sessions/2026-12-15-090230-pc2-full-check.md). Changed: [current task](current-task.md),
[Auburn tip emulator](concepts/auburn-tip-emulator.md) (PC 2 check), [patterns](patterns.md) (`AUBURN_ROOT`),
[setup plan](plans/2026-12-11-project-setup.md) row 7.

## [2026-12-15T12:57:11+01:00] checkpoint | Grilling session: scan co-pilot overview
Snapshot: [session](sessions/2026-12-15-125711-grill-scan-copilot-overview.md). New:
[scan co-pilot overview](plans/2026-12-15-scan-copilot-overview.md) (decisions accepted one by one, whole not yet
confirmed), [open SPM data and BTR code](concepts/open-spm-data-and-btr-code.md),
[university cluster](concepts/university-cluster.md). Changed: [current task](current-task.md),
[Auburn tip emulator](concepts/auburn-tip-emulator.md) (spec facts), [gotchas](gotchas.md) (PyTorch OpenMP conflict),
[decision guide](plans/2026-12-14-decision-guide-3-10-1-12.md) (superseded), [project overview](project-overview.md).

## [2026-12-15T13:06:44+01:00] build+review | Simulator v2, 1.12 noise research, overview critique (PC 1)
New `scripts/afm_loop.py` (noise before controller, PID) and `scripts/auburn_pid.py` (flagged PI hook in Auburn);
v1 `scripts/dt_feedback.py` unchanged. Filed [quality score and noise research](concepts/quality-score-noise-research.md)
and [9-critic overview critique](plans/2026-12-15-overview-critique.md). Overview itself unchanged.

## [2026-12-15T13:13:55+01:00] research | Prior work per topic (7 scouts, PC 1)
Filed [prior work](concepts/prior-work.md) with seven topic pages; three gotchas added (blind-test imports, MCP 2.x,
scikit-image). Plan unchanged.

## [2026-12-15T14:25:00+01:00] decision | Scan co-pilot scope and milestone plan
User adopted amendments after the critique and approved the milestone plan with changes (1.12 experiment at once,
overnight mode, package folder). [ADR-0003](decisions/0003-scan-copilot-scope-and-working-mode.md),
[milestone plan](plans/2026-12-15-milestone-plan.md), [overview](plans/2026-12-15-scan-copilot-overview.md).
New: `scripts/afm_sim.py` (unified simulator loop, PC 2), [novelty re-check](concepts/novelty-claims-recheck.md).

## [2026-12-15T14:27:40+01:00] checkpoint | PC 2: plan approved, unified simulator, re-checks, Nanosurf dataset
Snapshot: [session](sessions/2026-12-15-142740-pc2-plan-approved-sim-dataset.md). New:
[Nanosurf dataset](concepts/nanosurf-roughness-silicon-dataset.md),
[novelty re-check](concepts/novelty-claims-recheck.md). Changed: [current task](current-task.md).

## [2026-12-15T14:45:00+01:00] checkpoint | PC 2: track briefs, planning session ends
Snapshot: [session](sessions/2026-12-15-144500-pc2-tracks-handoff.md). New track pages:
[A](plans/track-a-tip.md), [B](plans/track-b-sim-control.md), [Q](plans/track-q-quality.md),
[T](plans/track-t-transformer.md). Changed: [milestone plan](plans/2026-12-15-milestone-plan.md) (tracks, git rules),
[overview](plans/2026-12-15-scan-copilot-overview.md) (amendment 14), [current task](current-task.md).

## [2026-12-15T14:50:00+01:00] decision | Machine names; WaveMode-like option
User: PC 1 is now "PC Tim", PC 2 "PC Nick", PC 3 "PC 3" (root `CLAUDE.md`,
[milestone plan](plans/2026-12-15-milestone-plan.md), track pages). A small WaveMode-like feedback option in the
simulator is accepted ([track B](plans/track-b-sim-control.md), package B1w).

## [2026-12-15T17:20:00+01:00] setup | PC 3 ready; PyTorch verified, added to environment.yml
Track T session on PC 3: env, Auburn package and PyTorch 2.15.0 (conda-forge `cuda134_mkl`) installed;
`scratches/torch_check.py` and all twelve self-checks pass. `environment.yml` now lists `pytorch=*=cuda*`.
Details and install gotchas: [track T](plans/track-t-transformer.md).

## [2026-12-15T17:40:00+01:00] build | Track T: T1 data pipeline, model, first overnight run (PC 3)
New `copilot/learned/` (`tipnet`, `data`, `train`; self-checks pass) and `scratches/t1_overfit.py`. 129,600 windows
built from track A's lists; query-token heads replaced by pooling after they learned nothing; run `t1_run1` started
17:37 (9 h budget). Details: [track T](plans/track-t-transformer.md). Correction: the previous entry's time
17:20 should read about 16:58.

## [2026-12-15T17:50:00+01:00] checkpoint | Track A: A2 detector through the harness, val 28 to 15 missed (PC Tim)
Sparse-scene lists, valley-sharpness measurement, textured sparse scenes, A2 self-check, per-class table; refit on
12750 scans running. Snapshot: [session](sessions/2026-12-15-175000-pc-tim-track-a-a2-detector.md). Changed:
[track A](plans/track-a-tip.md), [plans index](plans/index.md), [current task](current-task.md).

## [2026-12-15T17:55:00+01:00] build | Track T: repeatable CPU inference (T2 part 1, PC 3)
New `copilot/learned/infer.py` (stateless CPU estimator, fixed threads and batch shape); bit-identical across calls,
fresh estimators and fresh processes, causal. `data.prepare` shared by training and inference.
Details: [track T](plans/track-t-transformer.md).

## [2026-12-15T18:02:21+01:00] checkpoint | Track A: refit pushed, handoff before clearing the session (PC Tim)
Val 13 of 40 missed at tau 0.977; user agreed to the graded information weight and to fixing the alarm level
ourselves. Snapshot: [session](sessions/2026-12-15-180221-pc-tim-track-a-handoff-before-clear.md). Changed: [track A](plans/track-a-tip.md),
[current task](current-task.md).

## [2026-12-15T18:35:00+01:00] build | Track T: network through the official harness; multi-folder data (PC 3)
New `copilot/learned/detector.py`: replay audit passed; official val with `t1_run1` at step 20,000: missed 26 of 40,
median latency 223.5, macro-F1 0.339 (baseline 38 / 357.5 / 0.102). `train.py --data a,b`. Version 2 sparse windows
built. Details: [track T](plans/track-t-transformer.md).

## [2026-12-15T18:36:45+01:00] checkpoint | Track A: information weight not built, three probes, proposal (PC Tim)
Graded weight and per-scan clean reference do not separate the clean SimuScan bacteria scans; candidates 1 and 2
not worth building; next-line "vanish" worth building as a catastrophic-event detector; removing the gate pays.
Snapshot: [session](sessions/2026-12-15-183645-pc-tim-track-a-probes-handoff.md). Changed:
[track A](plans/track-a-tip.md), [current task](current-task.md), [sessions](sessions/index.md).

## [2026-12-15T18:40:16+01:00] checkpoint | Track T: setup, T1 overnight run, T2 part 1 (PC 3)
Snapshot: [session](sessions/2026-12-15-184016-pc3-track-t-setup-t1-t2.md). Changed:
[track T](plans/track-t-transformer.md) (macro-F1 analysis, ideas, correction of the track A comparison),
[current task](current-task.md).

## [2026-12-15T19:25:00+01:00] build | Track T: figures of accuracy, own-error estimate and training data (PC 3)
`results/track_t/t1_figures.py`, `t1_training_data.py` and five PNGs. Finding: shapes are blurred and the radius
output unused; own-error estimate ranks well (0.71). Next agreed with the user: fair evaluation on windows where the
change is visible, with Villarrubia on the same windows; then a dense kernel decoder. Relay from track A: the
network may be called on every line. Details: [track T](plans/track-t-transformer.md).

## [2026-12-15T19:30:00+01:00] sync | PC 3 merge with track A's probes
`current-task.md`: both "completed" entries kept (track T, track A), "track A's latest" checkpoint link updated.
`log.md`: entries re-sorted by timestamp.

## [2026-12-15T21:45:00+01:00] checkpoint | Track T: fair evaluation, dense tip model, two overnight runs (PC 3)
Snapshot: [session](sessions/2026-12-15-214500-pc3-track-t-fair-eval-dense.md). Changed:
[track T](plans/track-t-transformer.md) (fair evaluation, dense model, lobe vs dense, `t2_dense1`, corrected times),
[current task](current-task.md).

## [2026-12-15T22:47:24+01:00] checkpoint | Track Q: report card of the 40 real files, structure against noise, handover (PC Nick)
Snapshot: [session](sessions/2026-12-15-224724-pc-nick-track-q-handover.md). Changed: [track Q](plans/track-q-quality.md), [plans index](plans/index.md),
[current task](current-task.md); [night plan](plans/2026-12-15-night-plan.md) added (written by the grilling session).

## [2026-12-15T23:15:00+01:00] checkpoint | Track B: packages done, 1000-scan false-alarm result, handover (PC Nick)
Snapshot: [session](sessions/2026-12-15-231500-pc-nick-track-b-handover.md). Changed: [track B](plans/track-b-sim-control.md),
[current task](current-task.md).

## [2026-12-15T23:40:00+01:00] decision | Track T: double-tip run not queued tonight (PC 3)
The supervisor's `t3_doubletip` was not queued: too little memory for a second dense run next to `t2_dense1`, and the
new options could not be smoke-tested under that memory pressure. Code built, uncommitted. Plan for the morning:
[track T](plans/track-t-transformer.md).

## [2026-12-16T04:45:00+01:00] checkpoint | Supervisor: autonomous night, retrained tip alarm not adopted (PC Tim)
Night jobs of tracks A and B finished. Retrained alarm kept as candidate `model_v2.npz` (tag `night-model-v2`), stored
alarm stays. Snapshot: [session](sessions/2026-12-16-044500-pc-tim-supervisor-night.md). Changed: [current task](current-task.md)
(morning briefing), [night log](plans/2026-12-16-night-log.md), [plans index](plans/index.md); report `results/night_report_2026-12-16.html`.

## [2026-12-16T06:15:00+01:00] build | Track T: night runs ended, t3_doubletip started, env updated (PC 3)
`t1_run1` and `t2_dense1` ended; `train.py` options `--double-share`, `--init`, `--until` passed the self-check with
free memory; `t3_doubletip` (double tips 25 % -> 33 % of changed-tip windows, from `t2_dense1`) runs until 09:50.
scikit-learn and mcp installed. Details: [track T](plans/track-t-transformer.md).

## [2026-12-16T08:35:00+01:00] report | Track T morning report (PC 3)
[Track T morning report](plans/2026-12-16-track-t-morning-report.md): `t2_dense1` cuts the visible-change tip error
to 4.0 nm (nominal 10.2); double tips not learned; radius beats the 18 nm bar on tune only; `t3_doubletip` until 09:50.

## [2026-12-16T09:01:01+01:00] checkpoint | Track T: handoff before clearing (PC 3)
Snapshot: [session](sessions/2026-12-16-090100-pc3-track-t-before-clear.md). New figures
`results/track_t/t2_results_overview.png`, `t2_training_curves.png`. Changed: [track T](plans/track-t-transformer.md),
[current task](current-task.md).

## [2026-12-16T09:45:00+01:00] update | Track T: t3_doubletip evaluated
`t3_doubletip` ended 09:20 (120,000 steps). Fair evaluation: double tips unchanged (6.31 / 7.09 nm vs nominal 5.89 / 6.40);
visible-change error 3.83 nm; radius 8.06 / 13.19 vs 9.88 / 9.47 (constant 18 nm). Figures redrawn.
[Morning report](plans/2026-12-16-track-t-morning-report.md), [track T](plans/track-t-transformer.md).

## [2026-12-16T09:45:30+01:00] checkpoint | Track T: t3 evaluated, handoff before clearing (PC 3)
Snapshot: [session](sessions/2026-12-16-094500-pc3-track-t-t3-evaluated.md). Next: radius from the dense map until 18:00.

## [2026-12-16T09:56:00+01:00] result | Track T: radius from the dense map, tip-removed image
Radius beats the constant 18 nm on both lists with a stated fallback; apex curvature rejected; tip-removed image better for
blunting, fracture, debris, not for double tips. [Track T](plans/track-t-transformer.md)

## [2026-12-16T10:44:36+01:00] checkpoint | Track T: live tip maps, double-tip diagnosis, handoff (PC 3)
Snapshot: [session](sessions/2026-12-16-104436-pc3-track-t-double-tip-diagnosis.md). Messages between track T and the supervisor now go through `messages/`.
## [2026-12-16T10:36:05+01:00] checkpoint | Track Q: write-up material done, score fixes, handoff before clearing (PC Nick)
Snapshot: [session](sessions/2026-12-16-103605-pc-nick-track-q-before-clear.md). A lag that cannot be measured is no longer graded perfect; the 40 real files are not affected.
Next: damage table with track A's final alarm. [Track Q](plans/track-q-quality.md)

## [2026-12-16T10:38:00+01:00] checkpoint | Track B: alarm runs, tip break, live tip, new viewer layout, handoff before clearing (PC Nick)
Snapshot: [session](sessions/2026-12-16-103800-pc-nick-track-b-before-clear.md). Changed: [track B](plans/track-b-sim-control.md), [current task](current-task.md).

## [2026-12-16T10:45:02+01:00] sync | Merge with origin (PC 3)
Resolved by hand: current-task.md (track Q's newer lines kept, track T's handoff line).

## [2026-12-16T11:10:00+01:00] update | Track B: dry rehearsals, option decide-after, image error with a fair reference (PC Nick)
Changed: [track B](plans/track-b-sim-control.md). Open for the users: use of `--decide-after 64` in the recording.

## [2026-12-16T12:05:00+01:00] update | Track B: double tip in the demo chain, detector arguments adopted (PC Nick)
Changed: [track B](plans/track-b-sim-control.md). Evidence: `results/track_b/double_tip_demo_400_423.txt`.

## [2026-12-16T12:28:00+01:00] checkpoint | Track A: final alarm model_v3, official table, page shortened (PC Tim)
Changed: [track A](plans/track-a-tip.md), [session](sessions/2026-12-16-124500-pc-tim-track-a-final-alarm.md).

## [2026-12-16T12:55:00+01:00] checkpoint | Supervisor: handoff before clearing (PC Tim)
Changed: [current task](current-task.md), [session](sessions/2026-12-16-125000-pc-tim-supervisor-before-clear.md), [messages to track T](messages/supervisor-to-t.md). Final alarm model_v3 accepted by the users; official table rerun by the supervisor; users pause to consolidate.
## [2026-12-16T12:46:41+01:00] checkpoint | Track Q: damage table with model_v3, paused for regrouping (PC Nick)
Changed: [track Q](plans/track-q-quality.md), [session](sessions/2026-12-16-124641-pc-nick-track-q-final-alarm.md).

## [2026-12-16T12:51:30+01:00] checkpoint | Track B: demo chain complete with the final alarm and the double tip, paused (PC Nick)
Snapshot: [session](sessions/2026-12-16-125130-pc-nick-track-b-demo-chain-final-alarm.md). Changed: [track B](plans/track-b-sim-control.md), [current task](current-task.md).

## [2026-12-16T13:55:23+01:00] update | Track B: size of each error in the demo, line warning, pause lifted (PC Nick)
Changed: [track B](plans/track-b-sim-control.md). Evidence: `results/track_b/error_budget_600_623.txt`.

## [2026-12-16T14:12:50+01:00] update | Track A: one command and guide for the organisers' blind run, tested from a clean clone (PC Tim)
Changed: [track A](plans/track-a-tip.md). Code: `copilot/detect/blind.py`, `copilot/detect/README.md`, `copilot/detect/environment-cpu.yml`.

## [2026-12-16T14:19:04+01:00] update | Track A: submission detector rescaled so that the organisers' default level 0.5 is ours (PC Tim)
Changed: [track A](plans/track-a-tip.md). Code: `copilot/detect/submission.py`, `copilot/detect/blind.py`, `copilot/detect/README.md`.
## [2026-12-16T14:15:25+01:00] checkpoint | Track B: error panel and line warning done, agent packages designed, handoff before clearing (PC Nick)
Snapshot: [session](sessions/2026-12-16-141525-pc-nick-track-b-agent-packages-before-clear.md). Changed: [track B](plans/track-b-sim-control.md), [current task](current-task.md).

## [2026-12-16T14:18:51+01:00] checkpoint | Track Q: optimisation loop in work, final report still to run (PC Nick)
Changed: [track Q](plans/track-q-quality.md), [session](sessions/2026-12-16-141851-pc-nick-track-q-optimisation-loop.md).

## [2026-12-16T14:45:00+01:00] update | Track Q: final report of the optimisation loop on unused seeds, text and limits drafted (PC Nick)
Changed: [track Q](plans/track-q-quality.md), [current task](current-task.md). Evidence: `results/track_q/tune_report.txt`, `results/track_q/tune_cost.py`.

## [2026-12-16T14:48:00+01:00] update | Track Q: one command makes a quality page from a single .nhf file (PC Nick)
Changed: [track Q](plans/track-q-quality.md). Code: `copilot/quality/report_page.py`; example: `results/track_q/report_page_example.png`.

## [2026-12-16T15:25:00+01:00] checkpoint | Track B: agent tunes, gives reasons, rescans, reports; judgement test with 36 runs (PC Nick)
Snapshot: [session](sessions/2026-12-16-152500-pc-nick-track-b-agent-packages-done.md). Changed: [track B](plans/track-b-sim-control.md), [current task](current-task.md).

## [2026-12-16T15:52:00+01:00] update | Track Q: quality page redesigned, two variants of the optimisation loop tested on unused seeds (PC Nick)
Changed: [track Q](plans/track-q-quality.md). Evidence: `results/track_q/variants_report.txt`. Code: `copilot/quality/tune_variants.py`, `copilot/quality/report_page.py`.

## [2026-12-16T16:58:00+01:00] update | Track Q: error budget in lateral size and a bound on the tip radius for real scans (PC Nick)
Changed: [track Q](plans/track-q-quality.md). Code: `copilot/quality/lateral.py`, `copilot/quality/report_page.py`.
## [2026-12-16T16:45:02+01:00] update | Track A: offline test of the second-apex answer prepared, report text and public file list updated (PC Tim)
Changed: [track A](plans/track-a-tip.md). Files: `results/track_a/d18_second_apex_kind.py`, `results/track_a/writeup_3_10_draft.md`.

## [2026-12-16T16:49:31+01:00] update | Public copy with history: script, dry run, ADR-0004 proposed (PC Tim)
New: [ADR-0004](decisions/0004-public-repo-filtered-copy-with-history.md) (users confirm), `publish/make_public_copy.py`. Nothing published.

## [2026-12-16T17:07:27+01:00] update | Track Q: contact rule tested on 90 simulated scanners, needs adjusting per scanner (PC Nick)
Changed: [track Q](plans/track-q-quality.md). Evidence: `results/track_q/scanner_check.txt`.

## [2026-12-16T18:01:18+01:00] decision | Public repo with history accepted by the users; git-publish workflow rewritten (PC Tim)
[ADR-0004](decisions/0004-public-repo-filtered-copy-with-history.md) accepted, [ADR-0001](decisions/0001-public-repo-generated-from-allowlist.md) superseded, [git-publish](workflows/git-publish.md) updated.

## [2026-12-16T18:13:04+01:00] update | Track Q: contact rule matched to the resonance passes on unused seeds, quality page after the design brief (PC Nick)
Changed: [track Q](plans/track-q-quality.md). Evidence: `results/track_q/matched_check.txt`, `results/track_q/matched_loop.txt`.

## [2026-12-16T21:04:20+01:00] checkpoint | Track Q: final optimisation report, quality page, contact rule, lateral error budget (PC Nick)
Snapshot: [session](sessions/2026-12-16-210410-pc-nick-track-q-page-contact-rule.md). Changed: [track Q](plans/track-q-quality.md), [current task](current-task.md).

## [2026-12-16T21:15:00+01:00] checkpoint | Supervisor: users' consolidation (no freeze, style rule, double-tip physics, publishing as filtered copy), results of t7/t9/t10 (PC Tim)
Snapshot: [session](sessions/2026-12-16-211500-pc-tim-supervisor-consolidation-evening.md). Changed: [current task](current-task.md).

## [2026-12-16T21:38:00+01:00] checkpoint | Track Q: report draft checked and corrected, cut version of the 1.12 text (PC Nick)
Snapshot: [session](sessions/2026-12-16-213800-pc-nick-track-q-report-check.md). Changed: [track Q](plans/track-q-quality.md), [current task](current-task.md), `results/supervisor/report_draft_2026-12-17.md`.

## [2026-12-16T21:34:44+01:00] decision | Cut version of the 1.12 text approved, report keeps "1.4 to 2.8 times faster" (user, PC Nick)
Changed: [track Q](plans/track-q-quality.md), [current task](current-task.md), `results/track_q/writeup_1_12_draft.md`, `results/supervisor/report_draft_2026-12-17.md`.

## [2026-12-16T21:50:00+01:00] checkpoint | Track B: takeover by Continue4, short page changes, gate for the new tip shape (PC Nick)
Snapshot: [session](sessions/2026-12-16-215000-pc-nick-track-b-takeover-tip-gate.md). Changed: [track B](plans/track-b-sim-control.md), [current task](current-task.md).

## [2026-12-17T01:10:00+01:00] update | Track B: ten lopsided recordings ranked, six scene videos final, switch for the new tip network (PC Nick)
Changed: [track B](plans/track-b-sim-control.md), section "Night of 2026-12-16 to 17".

## [2026-12-17T06:58:00+01:00] checkpoint | Track B: free-shape network passed the gate, two network scene videos qualify (PC Nick)
Snapshot: [session](sessions/2026-12-17-065800-pc-nick-track-b-network-scenes.md). Changed: [track B](plans/track-b-sim-control.md), [current task](current-task.md).

## [2026-12-17T17:00:00+01:00] checkpoint | Report grilling round finished: outline and numbers for the 2-page report (PC Nick)
Snapshot: [session](sessions/2026-12-17-170000-pc-nick-report-grill-outline.md). New: `results/report_grill/` (two pictures cut from the scene video). Changed by the user: no sentence on step 5,000 in the report.

## [2026-12-17T19:50:00+01:00] checkpoint | GrillMe_New before clearing: report round done, next the landing page and the HTML guide (PC Nick)
Snapshot: [session](sessions/2026-12-17-195000-pc-nick-grillme-handoff-before-clear.md). Changed: [current task](current-task.md). New since the last entry: `results/report_grill/pictograms/`.

## [2026-12-17T21:05:00+01:00] checkpoint | Guide grilling round finished: change list for `tour/index.html`, stop by stop (PC Nick)
Snapshot: [session](sessions/2026-12-17-210500-pc-nick-guide-grill-change-list.md). Changed: [current task](current-task.md). The guide becomes the project page (the report told visually, plus a few extras); 23 stops become 21.

## [2026-12-17T22:30:00+01:00] checkpoint | GrillMe_New before clearing: guide round done, guide rebuilt by other sessions, publishing round next (PC Nick)
Snapshot: [session](sessions/2026-12-17-223000-pc-nick-grillme-handoff-after-guide-round.md). Changed: [current task](current-task.md).

## [2026-12-17T23:15:00+01:00] checkpoint | Publishing grilling round finished: 51 questions answered, order of the final run confirmed, report version 011 (PC Nick)
Snapshot: [session](sessions/2026-12-17-231500-pc-nick-publishing-grill-result.md). Changed: [current task](current-task.md), `results/supervisor/report/report.tex` and the two report PDFs (one clause, commit `a658cfc`).
