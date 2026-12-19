# Track B: simulator, control, viewer, agent layer

Status: all packages done except B4; demo chain with the agent packages complete. Updated: 2026-12-16 21:50 (written by the planning session on PC Nick as
the starting brief; "Interfaces" and "State" by the track session). This page is the handoff of track B. The session that runs the track keeps the "State"
section current; other sessions do not edit this page.

## Start here
Read, in this order: [protocol](../protocol.md), [current task](../current-task.md),
[milestone plan](2026-12-15-milestone-plan.md) (rules and packages P0.1, B*, C1, M1, V1),
[ADR-0003](../decisions/0003-scan-copilot-scope-and-working-mode.md),
the overview's amendment 13 (what `afm_sim` does and its limits) in
[overview](2026-12-15-scan-copilot-overview.md), the critique sections "Simulator", "Control" and "Language-model
layer" in [critique](2026-12-15-overview-critique.md),
[novelty re-check](../concepts/novelty-claims-recheck.md) (speed papers), [gotchas](../gotchas.md).

## Scope
The one simulated world and everything that acts in it: sample classes, the feedback-loop simulator, the speed
planner (and later gain tuning), the log format with the viewer, and the MCP server with the demo.

## Owns
`copilot/contracts.py` and the end-to-end test (P0.1, drafted here, reviewed by track A before anyone builds on
it), `copilot/sim/` (with `afm_sim` moved in), `copilot/samples/`, `copilot/control/`, `copilot/log/`,
`copilot/viewer/`, `copilot/mcp/`. Does not edit the detector, tracker or official scoring code.

## Packages, in order
1. P0.1 shared interfaces as code plus the tiny end-to-end test: line record, tip description, tip-to-shape
   function, event and tracker records, log file format, simulator step. Move `scripts/afm_sim.py` and
   `scripts/villarrubia.py` into the package without changing their behaviour (self-checks must still pass).
2. B1 rough-silicon surface generator (tuned to the numbers on the
   [dataset page](../concepts/nanosurf-roughness-silicon-dataset.md)) and the microstructure class, both through
   `afm_sim`. Track Q needs the silicon generator first.
   B1w WaveMode-like feedback option in the simulator (small, about 1-2 h), tuned to the Nanosurf data; done when
   the default mode is unchanged and a simulated silicon scan matches the measured error spectrum and noise level.
3. B2 log writer and viewer, first version.
4. C1 speed planner with fixed gains; M1 MCP server and demo; V1 viewer second version; B4 further sample classes.
Done checks and times are in the milestone plan.

## Facts that save time
- `afm_sim`: one serial numba loop in nm and seconds, about 1.4 s per 1024 x 1024 scan; height and error channels
  for trace and retrace; default noise levels are not calibrated; at the defaults Auburn beads at 1 Hz never lose
  contact, unlike official Auburn's fixed parachute.
- Per-pixel speed planned from the previous line is published (Nguyen 2025, rule-based, no learning). Ours plans
  from the previous line's error signal with a fixed line time; their rule and the best constant speed are the
  baselines.
- The control goal comes from track Q's metric plus the feedback error signal, not from trace/retrace agreement.
- MCP: log file plus command file, four tools; `mcp` is pinned to 1.30.0 in `environment.yml`.
- WaveMode-like option (package B1w, accepted by the user 2026-12-15): the Nanosurf data was recorded in WaveMode,
  `afm_sim` models a contact-mode loop. Plan: an optional mode in which the feedback updates once per cycle (10 kHz
  in the data) on the peak deflection of that cycle; the default mode stays unchanged and bit-identical. Tune it so
  that the simulated error-channel spectrum (measured: band-limited, peak at 150-300 Hz) and the trace/retrace
  noise match the [dataset page](../concepts/nanosurf-roughness-silicon-dataset.md). Read Nanosurf's WaveMode
  documentation first: the description of the mode here comes from general knowledge and is Not verified. What it
  cannot give: proof of the response to changed gains or speed (the data has no such series).

- WaveMode, from a research subagent's web reading (2026-12-15; its quotes were not re-read by the track session):
  Nanosurf describes the feedback as "amplitude reduction" / "amplitude truncation" of a sinusoidal off-resonance
  oscillation held at a setpoint, with no background subtraction (nanosurf.com/en/wave; Nanosurf poster BPS 2023;
  Gunstheimer et al., arXiv 2506.16226: 1 kHz-1 MHz, 10-100 nm amplitude). Not a baseline-subtracted peak force.
  Generic off-resonance tapping loops sample the maximum once per cycle, then integrator, zero-order hold and half a
  period of delay (Kangül et al., Beilstein J. Nanotechnol. 15, 134, 2024); whether WaveMode does exactly this is
  Not found. Not found either: the meaning of the mV values (amplitude 30-94 mV, setpoint 4-7.6 mV; guess: free
  wave amplitude and truncation, about 10 %), the unit of I = 21000, a datasheet for WM0.3PTD (guess from sibling
  probes: about 0.3 N/m). Suggested model for B1w: per 10 kHz cycle, truncation = clip(h - (z - A), 0, 2A) at the
  wave's lowest point; error = truncation - setpoint; integrator only; hold; half-cycle delay.

## Interfaces (contract version 1, 2026-12-15)
- `copilot/contracts.py`: `TipParams` / `Lobe` (main apex plus lobes; `from_auburn` is exact), `render_tip`,
  `tip_half_width_px`, `ScanHeader` (+ `.official(scan_info)`), `Action`, `LineRecord` (+ `.official(...)`),
  `TipEvent`, `TrackerRecord`, `QualityRecord`, `Command`, `Message`, `ScanEnd`, protocols `World` and `Estimator`,
  log format (strict JSON Lines, base64 arrays, `dumps` / `loads`). Reviewed by track A 2026-12-15 ("ok to build
  on"); its two requests are in (probability validation as in the official harness; official header; optional
  `finalize()` documented). Later changes: note the version in the file and go through a merge session.
- `copilot/sim/dilate.py` (`dilate_tips`: surface and one tip per line to the contact image), `copilot/sim/world.py`
  (`SimWorld`, the `World` on `afm_sim`), `copilot/samples/scan.py` (`scan_sample`, `sample_world`: every sample
  class returns the same dict with truth), `copilot/log/` (`LogWriter`, `LogFollower`, `read_log`),
  `copilot/viewer/scan_view.py` (`ScanView`: display-free state of a scan rebuilt from its log).
- Shared end-to-end test: `conda run -n microhack python -m copilot.e2e` from the repo root.
- `copilot/tip/` belongs to track A (Villarrubia moved there); track B adds nothing to it.

- Added 2026-12-16, agreed with tracks A and T: record `tip_map` (`contracts.TipMap`), a tip estimate as a height map with
  `first_line`, `valid_depth_nm` and `eroding_kernel()`. The viewer draws them
  (`ScanView.tip_maps`). Track T writes one about every 16 lines; it helps for blunting, fracture and debris, not for double tips.

## State
Updated 2026-12-16 21:50 (session Nick-B-Sim_Continue4, PC Nick; took over from Continue3).
[Checkpoint](../sessions/2026-12-16-215000-pc-nick-track-b-takeover-tip-gate.md), before it [checkpoint](../sessions/2026-12-16-152500-pc-nick-track-b-agent-packages-done.md).

### Video scene, 2026-12-17 10:36: `video/scenes/h24_net.mp4` (6625730), viewer `--style video` after the users' two reviews; same recording n24, times unchanged.

### Afternoon of 2026-12-17: swap of the tip network (users' decision 08:55)
If the day training t13b (PC Nick, a variant on PC 3, until 15:00) is better, the scene h24_net is made again as a REPLAY: same recording n24, only the tip maps from the new
weights (they decide nothing; the agent never sees them). Rule agreed with the supervisor before any result: gate passed, video scene below 1.16 nm, not worse than t13 on
at least 6 of 10 test scans; **accepted by the users** (relayed by Hack_Supervisor, about 10:45); the better of the day's networks will be committed. Weights come as a new file; `t13_free_shape.pt` stays. About 15 minutes after the weights:
1. `conda run -n microhack python results/track_b/tip_gate.py --candidate copilot.learned.free_shape:LiveFreeShape --checkpoint <t13b.pt> --against results/track_b/tip_gate_t13.txt`
   (ends with "SWAP: yes" or "SWAP: no"; the t13 weights against themselves give "no", checked).
2. If yes: `python results/track_b/replay_tip_maps.py F:/MicroHack_3_ext/mcp_agent_runs/n24 F:/MicroHack_3_ext/mcp_agent_runs/n24b --checkpoint <t13b.pt>` (about 2 min on the CPU; writes REPLAY.txt).
   Checked: with the t13 weights the replay gives the recorded maps to 0.003 nm, all 1559 other log lines byte for byte, tip error 0.90 nm and the same times.
3. Rank (`rank_lopsided.py`), times (`video_times.py`), render with `--style video --seconds 35 --times setup_s=0 paused_s=1 evidence_s=2 decided_s=3.5 report_s=0 truth_s=4` (video style of the users' review, 09:46: badge, agent box, grey delivered tip, new-quality line, line numbers, no footer); push over `video/scenes/h24_net.mp4` only after the users' yes, else under a new name.
Wording: "tip pictures recomputed from the recorded scan with the improved network".
Deliver the replay with the same timing as `h24_net.mp4` (35.0 s); GrillMe_New adds the 1 s still start itself (`h24_net_hold.mp4`, users' third review, 10:55).

### Morning of 2026-12-17: state at 06:58 (start here)
- **Free-shape network t13 passed the gate** (`results/track_b/tip_gate_t13.txt`): video scene 1.16 nm against 2.10 for the reconstruction, shoulder 1 degree off, better in 10 of 10 test scans. GPU and CPU agree
  (0.002 nm in height on the 25 maps of `n24`, `results/track_b/net_gpu_cpu.py`). Weights `copilot/learned/models/t13_free_shape.pt` on PC Nick, **not committed** (supervisor's decision).
- Six scenes recorded again with `-TipShape free` (`n24`, `n25`, `n21`, `n29`, `n22`, `n6`): only **n24 (0.90 nm) and n21 (0.80 nm)** qualify; in the other four the agent exchanged the tip. Table `lopsided_net_6_runs.txt`.
  Pushed: `video/scenes/h24_net.mp4`, `h21_net.mp4`; `h25_net.mp4` was pushed by a loop before the check and does not qualify. Recommended: `h24_net` (quality number shown throughout; h21 shows "No number").
- The agent does not see the network's maps; with this goal it kept the tip in 9 of 17 recordings in all.
- `copilot.viewer --selfcheck` passes again (06:55, quieter PC); the failure at 23:49 was the load.
- Users choose in the morning: classical or network version, and which scene.

### Night of 2026-12-16 to 17
- **Scene videos, final with the present display (01:00):** PC Nick, `F:/MicroHack_3_ext/mcp_agent_runs/<run>/video_scan35.mp4` for `h24`, `h21`, `h25`, `h29`, `h22`, `g1_lopsided` (35 s: 31 s scan view, 4 s truth page;
  no tuning or report page, users' decision). `GrillMe_New` copies them to `video/scenes/`. Recommended: `h24` (tip error 1.8 nm, image error 2.9 -> 1.6 nm), then `h25`. `h21` shows "No number" for the quality most of the time.
  `g2_double/video.mp4` (55 s, with all pages) is for the HTML tour only.
- **Ten lopsided runs, seeds 20 to 29** (`h20` to `h29`, goal "I only want to count the features", CPU): ranking rule committed before the runs (`results/track_b/rank_lopsided.py`), result `lopsided_11_runs.txt`.
  Six of ten qualify, tip error 1.76 to 3.23 nm. Wording: "chosen from 11 recorded scans, by how close the estimate came to the truth". **With `g1_lopsided` the agent kept the tip in 7 of 11 and exchanged it in 4**, so
  "the same decision every time" holds only for the 36-run test. The script first rejected all ten because the transcripts are UTF-16; the rule was not changed.
- Render again: `python -m copilot.viewer --session <run>/session --agent <run>/agent.jsonl --out <file> --seconds 35 --times setup_s=0 paused_s=1 evidence_s=2 decided_s=3.5 report_s=0 truth_s=4`; no GPU needed; 14 min per
  video while the training runs. Times of alarm, hold, decision: `results/track_b/video_times.py` with the same options.
- **Switch for the new network is ready, off by default:** `--tip-shape free` (runner), `agent_run3.ps1 ... -TipShape free`. Tried with intermediate weights: works; one picture showed a separate second piece beside the tip.
- **If the gate is passed at 06:30:** record seeds 24, 21, 25, 29, 22, 6 again with `-TipShape free` (about 2.5 min each), rank, render as `video_net35.mp4`, send times and words to `GrillMe_New`. Users choose between both versions.
- Open: `copilot.viewer --selfcheck` failed one check at 23:49 (live window drawn 8 times, more than 8 wanted) while the training loaded the PC; repeat after 06:30.
- Second-apex network (t12) in the double-tip recording: users decide in the morning; about 45 min, only for the HTML tour, after the lopsided videos.
- **Users, 2026-12-16 evening:** 3D look yes; the moving tip stays; all other changes on screen short. The lopsided scene is in the video in any case. All further video decisions come from `GrillMe_New` or the
  users (copy to Hack_Supervisor). Adapter wording everywhere: "complete, untested on hardware".
- **The GPU belongs to ToBeAnounced's training (t13, free tip shape) until 06:30.** Until then every run and self-check on the CPU: `agent_run3.ps1 ... -TipDevice cpu` (one map every 16 lines), and
  `CUDA_VISIBLE_DEVICES=-1` before `--selfcheck-real`. With a full GPU that check ran into its 150 s limit; on the CPU it passes.
- **Gate for the new network shape:** `results/track_b/tip_gate.py --candidate module:class`. Passed if, at the recording's speed and gains: video scene median tip error at most 2.1 nm, shoulder within 45 degrees of
  the true side, and not worse than the present display in at least 5 of 10 test scans. Present display: `tip_gate_now.txt` (video 2.10 nm, test scans 2.05 to 4.26, delivered tip 7.4 to 7.9). If it fails, the reconstruction stays.
  The five test tips are in the script; they and scene seeds 0 to 3 and 6 stay out of training.
- The reconstruction depends on the loop: 3.1 nm on the video scene at 11 lines per second with the default gains, 2.1 nm with the gains the agent chose.
- Track Q's contact rule `matched` in the tuning tool: not switched. `optimise_variant` has no argument for our limits, and Continue3 found the same settings for five targets (one kind of sample, not rerun).
- Second-apex panel (track T) stays off unless blunt and fresh tips are wrongly "present" in at most 1 of 48 each.
- Nick asked at 21:20 about restarting this PC: it would stop the night's training; ask before long runs.

### Agent packages (a) to (d): done 2026-12-16 15:25
Full run with Claude Code, free-text goal: tuning, start, first opinion at the alarm, rescan as evidence, decision with a reason, second scan, report.
**Show `mcp_agent_runs/p3_double`** (PC Nick, external data folder: `video_55s.mp4`, `stills`); `p1_double` is the same without the rescan. Scene: double tip, **seed 6**.
- Record again (5 to 6 min): `mcp_agent_runs/agent_run2.ps1 -Tag <new> -TipAfter double -DecideAfter 64 -Seed 6 -Goal "My goal: a high-quality image, I want to measure the feature sizes. I have
  only a few tips left, so be sure before you use one."`, then the viewer as below with `--seconds 55`. The words "few tips left" make the agent ask for the rescan; without them it did not (1 run).
- Why seed 6 and not 0: at 7.1 lines per second seed 0 stops for the decision at line 284, before the second tip is found (295). First stop with the second tip found, seeds 0 to 11: 9 of 12 at 7.1
  lines per second, 10 of 12 at the old settings. Second scan without a false alarm for seeds 0, 1, 2, 6 at three settings. Seed 6 is a chosen example.
- Why 55 s and not 40: two pages more, tuning (6 s) and report (8 s).
- (a) `copilot/mcp/tuning.py`, tool `tune_settings(target_nm)`, `--wait-start 180`: test patch from stream 3, Ki at most 10,000, at most 11 lines per second. In the runs the agent chose 0.1 nm: error 0.133 -> 0.093 nm
  (estimates on the patch), scan 176 -> 107 s. A constant speed chosen this way replaces the speed planner for the session.
- (b) `copilot/mcp/report.py`, tools `get_report_facts`, `save_report`. Facts from logs only. `save_report` names numbers of the text that the facts do not hold; it cannot find a right number in the wrong place.
  Line ranges: the 24 lines before the first sign of a change are called uncertain (longest delay seen: 23).
- (c) `reason` on suggest, continue, exchange_tip, stop. **Test, 36 runs** (3 goals x 2 tips x 6 scenes, seeds 1, 2, 3, 5, 6, 7; `results/track_b/judgement.py`, `judgement_36_runs.txt`, picture `judgement_page.png`):
  same decision in all 6 scenes of every field. Blunt: widths exchange, heights and count continue. Double: widths and count exchange, heights continue.
  Right against the true surface: **30 of 36** if ghosts count as wrong objects; the 6 are double tip with heights. The agent's argument there (real objects keep their height, leave the ghosts out) holds: 0 to 2 % of the
  real objects have a wrong height; with that reading, looked at after the runs, 36 of 36. A fixed rule on the quality number reaches at most 24 (or 30) of 36 even with the best minimum per goal, chosen
  afterwards: blunt scores 0.42 and double 0.55, so no minimum keeps the blunt tip and exchanges the double one, as counting needs. Always quote both numbers.
- (d) `act` kind rescan (`copilot/mcp/evidence.py` of Tim-SimuScan): once per decision; the rescanned heights are in the log entry `rescan_result` and the viewer shows them under their first scan.
- Scenes of the test: taken from those where the second tip is found before the first stop (10 of 12 looked at), so it measures the judgement, not the detection. State this with the numbers.
- Text for the report and file list for the public repo: [report text](track-b-report-text.md).
- Limits: simulation and one kind of sample; one agent model (Claude Code with `sonnet`); scan speed 5 times real time in the judgement test.

### Look of the video and second scene (users' points of 17:00 and 17:30 on 2026-12-16; 3D look accepted by them at 19:00)
Runs with Claude Code on the GPU of PC Nick: `F:/MicroHack_3_ext/mcp_agent_runs/g1_double` (55 s, goal sizes, few tips left) and `g1_lopsided` (45 s, goal "only count the features": the agent chooses
11 lines per second, keeps the heavily worn tip and says so in the report). Each with `video.mp4`, `stills`. Fallback: `p3_double` on D: (its report says "tip error 0.0 nm", see below).
- Record again: `mcp_agent_runs/agent_run3.ps1` on D: (writes to F:), options as before; new `-TipAfter lopsided`. About 5 min per run, rendering 5 to 10 min. Rendering on a busy PC is slow: one at a time.
- In the log of `g1_double` one `&lt;` in the agent's reason was changed by hand to `<`; the runner now does this itself.
- Tip panel, `copilot/viewer/tip_body.py`: 3D body from a little below, turning gently; lines of equal height every 2 nm; outline = tip as delivered; 10 nm bar; pale = not measured. Two points are joined in the pale part.
  The drawing follows the newest estimate within 0.8 s; only numbers are exact, and they are renewed every 16 lines.
- `copilot/mcp/live_tip.py`: network map every line on the GPU (about 20 ms with its preparation), every 16 lines on the CPU; same numbers to 0.0003 nm. `--tip-device cpu|cuda`. After the alarm the first map with 40 lines
  since the change stays. Then **blind reconstruction** (Villarrubia) from the lines since the alarm takes over when it is closed on all sides, about 110 lines after the alarm: the only estimate here that shows a lopsided tip.
  Scene seed 6: tip error 7.7 nm (delivered tip) -> 5.3 (network) -> 2.1; image error 3.5 -> 2.2 nm. Five lopsided tips tried on two scenes each: the network stays nearly round on all.
- **Trap:** PyTorch's fast path for transformer layers gives other numbers on CUDA than on the CPU (up to 1.2 nm in a map, torch 2.15, also in double precision).
  `torch.backends.mha.set_fastpath_enabled(False)` cures it. Every GPU evaluation of track T's networks in eval mode needs it.
- "Tip error 0.0 nm" in the report of `p3_double`: without a tip change the tracker keeps the delivered tip, which is then compared with itself. Report facts and panel now say "not measured" / "no change".
- Constant playback speed, soft changes of pages and panels, trial scans one after the other, rescanned lines 2.5 s before the decision.

### Handoff: what to do next
**Users' decisions for the demo** (2026-12-16, relayed by Hack_Supervisor and GrillMe_New): recording Thursday 08:00-10:00, chain
complete Wednesday night. Video: the operator's view live, no truth on it, with the live tip picture as the main idea; at the end
one frame "check against the truth". Tip error: rms height difference, apexes aligned, nominal tip as reference. Seed 0 is called a
chosen example, with the 24-seed table beside it. No publishing work until the users say so.

Added about 12:20 to 12:45, relayed by Hack_Supervisor: final alarm is model_v3 (N1); `--decide-after 64` yes, with a marker at the
alarm; live part of the video 40 s, main scene double tip, blunt tip as backup; playback speed shown, no hidden cuts; tip radius
option (a): words and picture must give the same number; final rehearsal Thursday morning.

1. **The demo chain is complete** (written before the agent packages; runs, scene and video length: see above). Order on screen in the double-tip scene: alarm (line 210) -> marker "the agent would
   exchange the tip here" -> scan runs on -> second tip found (295) -> quality 0.58, agent exchanges -> second scan 0.95 -> before and
   after -> check against the truth.
   - Record again: `mcp_agent_runs/agent_run.ps1 -Tag <new> -TipAfter double|blunt -DecideAfter 64 -Speedup 1 -Goal "My goal: a high-quality
     image, I want to measure the feature sizes."` (external data folder; 5 to 6 min, two runs at once are fine). Speed 1 matters: at 4 the
     agent's first suggestion comes 60 to 100 lines late.
   - Video: `conda run -n microhack python -m copilot.viewer --session <run>/session --agent <run>/agent.jsonl --out <run>/video_40s.mp4
     --seconds 40` (playback about 15x, shown on screen); `--stills <folder>` for pictures.
   - Runs to show: `n1_double_3` (newest, with the error panel); backup `n1_blunt` (each with `video_40s.mp4` and `stills`). Seed 0, chosen example.
   - How it works: the alarm says only "tip change detected"; its damage kind is never used (it calls 35 of 48 bluntings double).
     "Double tip" comes only from `copilot/doubletip/`, whose finding joins the alarm's hold. The marker shows the agent's real answer (command
     `suggest`, logged, no effect on the scan). After an alarm the tip grade is withheld if the estimated round tip looks fresh (grade above 0.9).
     The scan holds at a quality alarm, or 64 lines after the alarm once there is a quality number, at the latest after 128 lines.
   - Numbers with model_v3 (simulation): scene rule **48 of 48** at 512 lines, median delay 8 lines, no false event on 48 fresh scans
     (`results/track_b/demo_seeds_500_547_model_v3.txt`). Double-tip chain, seeds 400-423 (`double_tip_demo_400_423.txt`): alarm 24 of 24, second tip 24 of 24 at
     line 271 median, none on 24 blunt and 24 fresh scans; image error, fresh tip removed -> viewer 1.70 -> 0.92 nm (true tip 0.90), blunt 3.34 -> 2.01
     (1.43); tip error 0.11 nm against 4.87. That one is so small because the true second apex has the assumed shape.
2. **Open, small, not started because of the pause:**
   - Radius option (a) is not needed: the video shows the double-tip scene only, the blunt run stays as backup as it is (users, 13:15).
   - Not run with model_v3: the sparse bench, the 1000-scan bench (1 h 36 min on an idle PC) and the self-checks of the false-alarm benches.
   - Users to choose: mid-line page (`results/track_b/midline_page.py 36 OUT.png`; track A's test rerun, same numbers, item 5).
   - Nanosurf data in the video: accepted; track Q's still `results/track_q/repeat_still.png`, 10 s right after the live part.
   - Announced, not decided: new double-tip training data that may change the scene.
   - Tell the viewer about real behaviour: squarish artefacts in the tip-removed image just after the change; tip error of the network rises after
     about line 330 of a whole blunt scan.
   **Done after the pause (13:15 on):**
   - **Size of each error** (panel below the quality): tip, feedback lag, noise in nm rms, estimates on the lines since the last tip change.
     Checked against the truth, 24 new seeds (`results/track_b/error_budget_600_623.txt`), median estimate / truth: double tip: tip 1.52 / 1.59, lag
     0.16 / 0.17, noise 0.03 / 0.03; blunt: 2.74 / 2.73, 0.17 / 0.17, 0.03 / 0.03; fresh tip at 9 Hz: lag 0.17 / 0.21; 20 times the sensor noise: 0.28 / 0.27.
     Each value follows its own cause. Claim: "estimated size of each error, in simulation"; no shares, no sum.
     Noise is `copilot/mcp/budget.py` and not the score's `noise_nm`, which also counts what the lag leaves at fast sharp edges (0.14 instead
     of 0.03). The tip value and grade use 12 reference surfaces since then (with 2 the nm value read 15 to 25 % low, grades differ by 0.02 at most).
   - **Line warning** (track Q's `copilot/quality/line_check.py`): logged as a message, marked in the viewer, no effect on grades. No false warning in 96
     chain scans (double tip, debris, blunt, fresh). Our simulator has no such lines, so the demo shows none.
3. **Thursday morning:** final rehearsal, then the recording 08:00 to 10:00.
4. **Later:** moving the benches out of the package, before publishing (users).
   - Another alarm model in the bench: `conda run -n microhack python -m copilot.control.false_alarms_repeat --model <npz>
     --out <new folder> --detach` (1000 scans, 1 h 36 min on an idle PC); several runs in a row:
     `c1b_chain/chain.py` in the external data folder. Compare with `results/track_b/c1b_compare.py`. A model with new
     inputs needs its detector code first.
- **Frozen on PC Nick while a run is active** (a restart would recompute everything): `copilot/control/speed.py`,
   `copilot/control/false_alarms.py`, `copilot/sim/afm_sim.py`, `copilot/sim/world.py`, `copilot/detect/tip_event.py`,
   `copilot/detect/estimator.py`, `copilot/detect/model_v1.npz`, `copilot/features/lines.py`. Track Q's job also needs
   `copilot/sim/`, `copilot/samples/` and `copilot/contracts.py` unchanged.
- **Rule agreed by the users** for a new alarm: false alarms on our simulator clearly lower (target under 10 %), no more
   misses than the stored model beyond chance, delay not worse.
5. **Mid-line tip break in the demo** (users want it as a point; recording Thursday morning). Track A's check:
   `copilot/detect/midline.py` (on origin), one `MidLineCheck` per scan, `score, pixel =
   check.step(height_trace, height_retrace)`, alarm at score >= `midline.LEVEL` (70), no score in the first 80 lines. Track A's
   numbers, rerun on PC Nick 2026-12-16 with the same result, fresh entries 20-59, level fixed on 0-19: found 14 of 19 breaks with visible_px >= 20, 0 of 5 with
   1-19, 0 of 16 with 0 (no sign on that line); 0 of 40 undamaged twins flagged. Candidates to show: entries 36 (fracture), 32 (double tip),
   48 (fracture). Rules: say it is a chosen example with the numbers beside it; do not claim the pixel (4 of 14 marks are 100
   to 800 px off); say "our loop simulator, not part of the official result".
6. B4 is the first thing cut.

### Done
- P0.1 done on PC Nick: contracts v1, move of `afm_sim` and `villarrubia` (self-checks rerun after the move, both
  print "all checks passed", `afm_sim` including the Auburn part), end-to-end test passes; `render_tip` as float32
  is bit-identical to Auburn `tip_kernel` on 74 sampled tip states.
- B1 done, self-checks rerun by the track session: `python -m copilot.samples.silicon` and
  `python -m copilot.samples.microstructure` (through `conda run -n microhack`, as everywhere).
  - `silicon_surface(shape, pixel_size_nm, seed, sq_nm=0.2, corr_nm=7.0)`, `silicon_scan(seed)` with presets
    `SILICON_TIP/LOOP/NOISE`, `scan_statistics` (the dataset page's definitions). Three seeds land inside all 8 gated
    ranges of the Nanosurf data (Sq 0.183 nm, trace/retrace correlation 0.876, difference 91 pm, adjacent lines
    141-142 pm). The data's 6-8 nm correlation length is the fast-axis value after the loop's low-pass; the slow
    axis shows about 4 nm, so `silicon_scan` uses a true surface of 0.24 nm and 3.7 nm. Not reproduced: single line
    jumps (the simulator has none) and the error rms (0.147 nm against 0.17-0.23 nm; contact mode, not WaveMode).
  - `microstructure_surface / _params / _scan`, `edge_mask`; kinds lines, trenches, vias, steps, pillars, mixed. At
    10 Hz the mean error is 2 to 8 times larger on the edge mask than off it, which is what the speed planner uses.
- B2 first version done: `python -m copilot.viewer <log> [--out x.png|x.gif] [--follow]`, `--demo`, `--selfcheck`.
  The demo log uses an oracle estimator (it reads the truth), so its figure is a layout demo, not a result.
- P0.1's done-check holds on all three PCs (reported by Hack_Supervisor, 2026-12-15 evening).
- B1w done: `LoopParams(mode="wave", wave_hz, wave_amp_nm, wave_scale)` in `afm_sim`, presets and
  `silicon_wave_scan` in `copilot/samples/silicon_wave.py` (self-check `python -m copilot.samples.silicon_wave`).
  Default mode bit-identical to the version before (track session's own comparison: 40 varied runs, 560 arrays).
  - Error channel in wave mode: deflection at the wave's lowest point minus setpoint, nm, held per cycle;
    height + error / wave_scale = contact height plus noise.
  - Inside the real range (3 seeds): the 8 height statistics, error rms 0.178 nm, spectrum peak 174-219 Hz and the
    half-power band. Not matched: trace/retrace error correlation -0.64 (data -0.69 to -0.82), track Q's g 0.71
    (data 0.42-0.64; true value in the model 1), error density up to 8 % low at 200-600 Hz and 15 % high above
    800 Hz. `SILICON_WAVE_LOOP_SCALED` (1.9) is an empirical fit without a known cause: not an explanation.
  - Subagent findings, not rechecked: the 0.37 nm/mV error scale holds only for Albert (others about 0.29, 0.20,
    0.18), so setpoints are 1.36-1.56 nm and amplitudes 11-17 nm; Ki from the spectra 656-1374 1/s.
- M1 built, self-check rerun by the track session: `python -m copilot.mcp.demo --selfcheck` (scan runner, MCP server
  with four tools, scripted client, both goal scenarios). Start and registration: `copilot/mcp/README.md`.
  `mcp==1.30.0` is in `environment.yml`. Not real yet: tip, event and tip score come from an oracle, the client is
  scripted, and no run with Claude Code as the agent has been done (done later, see below).
- `LogFollower` now skips a broken log line and keeps it in `bad_lines`.
- PC Nick's env holds everything in `environment.yml` (2026-12-15 19:50): PyTorch 2.15.0 `cuda134_mkl` from conda-forge,
  `scratches/torch_check.py` passes (numpy, numba and the GPU in one process); `mcp` 1.30.0 and scikit-learn 1.10.0 from
  pip. No `conda env update` was needed or run.
- C1 speed planner built: `copilot/control/speed.py` (rule in its docstring), bench `copilot/control/bench.py`, figure
  and table `results/track_b/c1_speed_vs_error.png/.csv`. Self-checks: `python -m copilot.control.speed`,
  `python -m copilot.control.bench --selfcheck`; full run `python -m copilot.control.bench` (22 min).
  - Result, time saved at the error of constant speed at 8 Hz, medians per class, simulation only. Subagent's run
    (8 test seeds): planner 52-64 % on the six microstructure classes, Nguyen-type rule with our tuned threshold
    37-54 %. Track session's rerun on 4 seeds nobody had used: planner 48-66 %, tuned Nguyen rule 25-54 %.
    Both at default gains and at near-limit gains. At the 16 Hz error the planner saves 31-46 % in the rerun.
  - No gain on rough silicon (-3 to -1 %). Single samples can gain nothing: in the rerun one of 4 lines and one of 4
    trenches samples gave -1 %.
  - Caveats: planner and simulator share similar loop physics; not tried on real data; the Nguyen rule is rebuilt
    from our notes with stated assumptions (as published, 3.5 nm, it saves little on these samples). The planner was
    redesigned after looking at earlier test seeds; the reported seeds were new.
  - No 100-seed night run: 8 seeds and the rerun agree, more seeds would not change the answer.
- M1b done: `--brain real` runs the MCP demo with track A's `TipTracker`, track Q's `quality_score` and `SpeedPlanner`
  (`copilot/mcp/real.py`; self-check `python -m copilot.mcp.demo --selfcheck-real`, rerun by the track session). The
  parts get only recorded lines and a reduced header; replaying the log alone reproduces their records.
  - Demo seed 0: break at line 200, event at 220, grade 0.39 at 283; goal "high quality": exchange, second scan 0.95;
    goal "overview": continue. The scene and seed were chosen because the chain works there; say so when shown.
  - Over seeds (tip 2 to 15 nm, abrupt fracture): event found in 22 of 24 (subagent) and 12 of 12 (track session, new
    seeds 100-111), median delay 59 and 63.5 lines, one false event in each set, none with a fresh tip (36 scans). Alarm
    from the tip grade: 8 of 24 and 8 of 12, together 16 of 36. Main reason: the kind is often called double tip or
    debris, and then track Q's tip grade is withheld. Kind right in 4 of 22 and 2 of 12. Track A informed.
  - Fixed line time in the demo, not target mode: in target mode track Q's raw-data check refused a score, and at 8 Hz
    the tracker marked good lines invalid (subagent's findings).
- `ScanView.tip` no longer returns the tip from before the last event.
- M1's done-check is met on the demo scene: Claude Code (Sonnet 5.5, headless) ran both scenarios with the real parts on
  seed 0, 2026-12-15. "High quality": exchanged the tip at the event's hold (line 221), second scan 0.95. "Overview":
  continued, final quality 0.40. It decided at the tip event, before a tip grade existed. The tool descriptions suggest
  the goal levels it chose, and a simple rule would decide the same. Records: PC Nick, outside the repo, folder
  `mcp_agent_runs` next to the other external data.
- Demo after track A's tracker change (4107cb6) and a later, averaged reading of the damage kind: seeds 300-323, event in
  24 of 24, alarm from the tip grade in 19 of 24, no false event. This replaces the numbers of the bullet above.
  Random damage on the same surfaces (24 scans each): fracture 10-30 nm, grade in 9; debris, grade wrongly given at some
  point in 2; **double tip: event in only 1 of 24**, so double tips go unnoticed in this scene.
- C1b done, C1's done-check complete: `copilot/control/false_alarms.py`, stored model, alarm level 0.886. Night run of
  1000 scans (500 clean, 500 damaged) finished 2026-12-15 23:12; table: `results/track_b/c1b_false_alarms_stored_model.txt`.
  Evaluated again by the track session from the raw rows; the first 192 scans repeat the earlier run exactly.

  | Arm | False alarms on 500 clean scans [95 %] | Missed / premature of 500 damaged | Median delay |
  |---|---|---|---|
  | official output | 29 = 5.8 % [4.1, 8.2] | 61 / 8 | 21 |
  | our loop, constant speed | 130 = 26.0 % [22.3, 30.0] | 65 / 44 | 31 |
  | planner, fixed line time | 171 = 34.2 % [30.2, 38.5] | 46 / 60 | 29 |
  | planner, target mode (about 5x faster) | 139 = 27.8 % [24.1, 31.9] | 82 / 52 | 28 |

  - **The planner with fixed line time adds false alarms**: +8.2 points [+4.7, +11.6] against constant speed; the 404 clean
    scans not in the first run alone give +8.2 [+4.3, +12.0]; with the official confounders added +5.6 [+2.5, +8.7].
    This replaces the earlier "no clear increase" from 96 scans.
  - Target mode: no increase shown, +1.8 [-1.1, +4.7], but fewer events found in time (10 gained, 35 lost); with the
    confounders that loss is not there (16 gained, 15 lost).
  - The larger finding stands: the stored detector alarms far more often on our loop than on the official output. Lower
    noise is part of it (with confounders 11.0 %), 5 nm/px most of the rest. Official numbers are unaffected.
  - Do not freeze the plan from early on: it raised the false alarms (49 of 96, subagent's run).
  - `false_alarms_repeat.py`: the same test with another model; self-check passed, a 2-scan detached run worked. Seeds
    7,000,000-7,099,999 and `damage_kinds.py` 400-423 must stay out of training and tuning.
- C1b repeat with track A's retrained model, 2026-12-16 01:15-04:26, the same 1000 scans (recordings checked equal). Three
  alarms: stored model at 0.886 (above), stored model at its pooled level 0.94185, model_v2 at its pooled level 0.88835.
  Each cell: false alarms on 500 clean scans [95 %]; missed / premature of 500 damaged; median delay in lines.

  | Arm | stored, 0.886 | stored, 0.94185 | model_v2, 0.88835 |
  |---|---|---|---|
  | official output | 5.8 % [4.1, 8.2]; 61 / 8; 21 | 2.2 % [1.2, 3.9]; 85 / 2; 30 | 4.8 % [3.2, 7.0]; 50 / 7; 21 |
  | our loop, constant speed | 26.0 % [22.3, 30.0]; 65 / 44; 31 | 17.0 % [14.0, 20.5]; 96 / 28; 40 | 5.2 % [3.6, 7.5]; 69 / 6; 29 |
  | planner, fixed line time | 34.2 % [30.2, 38.5]; 46 / 60; 29 | 20.4 % [17.1, 24.2]; 72 / 32; 40 | 10.8 % [8.4, 13.8]; 52 / 14; 25 |
  | planner, target mode | 27.8 % [24.1, 31.9]; 82 / 52; 28 | 17.2 % [14.1, 20.8]; 105 / 31; 46 | 7.0 % [5.1, 9.6]; 94 / 9; 29 |
  | constant, with confounders | 11.0 % [8.5, 14.0]; 82 / 19; 29 | 3.8 % [2.4, 5.9]; 127 / 5; 36 | 3.4 % [2.1, 5.4]; 74 / 4; 26 |
  | planner fixed, with confounders | 16.6 % [13.6, 20.1]; 59 / 26; 27 | 7.4 % [5.4, 10.0]; 87 / 10; 32 | 6.0 % [4.2, 8.4]; 55 / 6; 23 |
  | planner target, with confounders | 12.8 % [10.2, 16.0]; 83 / 17; 34 | 4.2 % [2.8, 6.3]; 120 / 7; 40 | 5.8 % [4.1, 8.2]; 76 / 8; 26 |

  - **model_v2 against stored at 0.886, scan by scan:** constant speed, false alarms 110 gone, 6 new; missed +15 / -11
    (+0.8 points [-1.2, +2.8]). More misses are not shown in any arm; target mode comes closest, +2.4 points
    [-0.1, +4.9]. Damage found in time rises in all seven arms (constant speed 47 gained, 13 lost). Median change of the
    delay 0 lines in all arms.
  - **The level alone does not do it:** the stored model at 0.94185 still gives 17.0 % at constant speed and misses more
    in every arm (+4.6 to +9.0 points). Against it model_v2 misses fewer in six arms; in target mode this is not shown
    (-2.2 points [-4.7, +0.3]).
  - **On these scans model_v2 meets the users' rule at constant speed.** The planner with fixed line time stays at 10.8 %,
    5.6 points [+3.1, +8.0] above constant speed: it still adds false alarms.
  - Limits: model_v2 was trained partly on our own loop at constant speed (`results/track_a/d2_mixed.py` in the tag; other
    seeds than ours), so this tests the kind of recording it was trained for. Planner recordings were not in its
    training.
  - **Valid for dense samples only:** all 1000 scans show dense kinds. Track A's split of its own fresh loop scans (exploratory,
    not rerun here): on sparse samples, mostly empty background, model_v2 misses more, 177 -> 233 of 397; on dense kinds
    no increase is shown, 116 -> 126 of 599 ([night log](2026-12-16-night-log.md)). Not repeated with this bench and its settings: `false_alarms.py` has no
    option for sample kinds or a fresh seed range. Done since with `false_alarms_sparse.py`, next bullet.
  - Tables: `results/track_b/c1b_false_alarms_model_v2.txt`, `c1b_false_alarms_stored_model_pooled_level.txt`, scan-by-scan
    comparison `c1b_compare.txt` (script `c1b_compare.py`). Raw rows: PC Nick, external data folder, `c1b_retrained`,
    `c1b_stored_pooled`.
- Sparse samples, 2026-12-16: `copilot/control/false_alarms_sparse.py`, 320 clean + 320 damaged scans, stored alarm at 0.886
  against model_v2 at 0.88835 on the same recordings. Our loop, constant speed: false alarms 16.6 -> 5.6 %; missed 135 -> 157
  (+6.9 points [+3.0, +10.7]); missed or early 149 -> 157 (+2.5 [-1.6, +6.6]). Official output: false 5.0 -> 1.6 %, missed
  133 -> 126 (-2.2 [-4.7, +0.4]). Track A's finding holds on our loop. Table: `results/track_b/c1b_sparse_v1_against_v2.txt`.
- Demo with model_v2, seeds 300-323, same scans: event found in 15 of 24 (model_v1: 24), median delay 177 lines (71), tip
  grade given in 6 (17), no false event with either. Tables: `results/track_b/demo_seeds_300_323_model_v1.txt`, `..._v2.txt`.
  Exploratory, alarm only, constant speed, 1024 x 1024 instead of 512 x 512: both find 24 of 24, median delay 105 and 50 lines.
- Planner mode recommended for the recording: fixed line time. Target mode misses more (94 against 52 of 500, model_v2), and in
  the demo chain it disturbed the tracker and track Q's score (earlier finding, not repeated with model_v2).
- Mid-line tip break: `TipBreak` in `copilot/samples/scan.py` (`sample_world(..., tip_break=, tip_after=)`), second contact row
  `h_retrace` in `afm_sim.scan_line`; without it bit-identical to before (168 arrays). 20 scans plus 20 twins:
  `copilot/samples/tip_break.py` (self-check passed). Seeds 7,070,000-7,079,999 stay out of training. `visible_px` in the
  truth says whether the break line shows the break at all. Not modelled: the height step of a shortened tip.
- Live tip, 2026-12-16: the real demo logs track T's `LiveTipMap` (one map per 16 lines from line 127) and writes `truth_000.json`
  beside the log, for the viewer only. Tip error on the demo surface, 24 seeds (300-323), constant speed, simulation, medians at
  seven lines from 207 to 495, as delivered -> network map: fracture 2 -> 15 nm 8.8 -> 4.2-5.7 nm (closer in 24 of 24 at each line); debris
  8.3 -> 6.2-6.9; **double tip 4.8 -> 4.5-4.9: no real gain**. Without a tip change the median error is 0.0-0.1 nm, but at line 207 the
  upper quartile is 3.1 nm: a wrong blunt tip appears there in some scans. Table: `results/track_b/live_tip_seeds_300_323.txt`.
  Image error after the change (lines 200-511, rms, the viewer's rule), same 24 seeds, medians: recorded / fresh tip removed from all
  lines / network maps removed / true tip removed: fracture 3.6 / 3.3 / 2.1 / 1.5 nm; debris 3.7 / 3.7 / 2.6 / 1.9; **double tip
  2.2 / 1.7 / 1.7 / 1.0: no gain over the fresh tip**; no damage 1.3 / 0.8 / 0.8 / 0.8. Quote the gain against "fresh tip removed".
- Viewer: `copilot/viewer/tip_compare.py` (truth file, `tip_error_nm`, `error_curve`, `image_error_nm`, `TipRemover`: each 16-line block with its
  own map, since the alarm comes late). On the trial session (seed 0, stored alarm): image error after the change 3.97 -> 2.03 nm, tip
  error 8.7 -> 4.5 nm (median, lines 200-283). One chosen scan, not a result over seeds.
- V1 done: `python -m copilot.viewer --session <folder> [--agent agent.jsonl] [--out x.mp4] [--stills <folder>] [--follow]`
  plays a whole session (tip exchange, hold, decision, before/after). Videos and stills of the Claude Code runs:
  PC Nick, external data folder, `viewer_v1`: use `high_quality_2.mp4` and `overview_3.mp4` (`overview_2` shows a fixed
  fault). To record again: `mcp_agent_runs/agent_run.ps1 -Tag <new name> -Goal "My goal: ..."`, then the viewer command. Stills looked at by the track session. Every screen says "simulated";
  tip and quality are marked as estimates. The live window was tested offscreen only.
- Demo fix after looking at the video: repeating the last speed profile after a tip event smeared edges that had moved
  (height error 0.37-0.72 nm on those lines). The demo now holds a constant speed there (0.26-0.29 nm; 3 seeds).
- Open for track B: B4 (biomolecule, many small molecules).
- Demo: when the tip grade is withheld after damage there is no overall quality number (before, it jumped to 0.93 with a
  broken tip). Current numbers: alarm from the tip grade in 17 of 24 (seeds 300-323); other damage, 24 scans each (400-423):
  fracture grade in 10, debris wrongly graded in 1, double tip noticed in 1.
- The tip grade after real damage is often too good (track Q); `get_status` says so. On the demo seed it is not (0.39
  shown, 0.42 with the true tip).
