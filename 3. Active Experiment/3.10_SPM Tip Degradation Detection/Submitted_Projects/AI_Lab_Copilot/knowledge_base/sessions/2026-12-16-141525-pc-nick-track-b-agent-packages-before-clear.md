# Session: PC Nick, track B: error panel and line warning done, agent packages designed, handoff before clearing

- Checkpoint: 2026-12-16T14:15:25+01:00
- Tool: Claude Code (session `Nick-B-Sim_Continue2`; the next one is `Nick-B-Sim_Continue3`)
- Task / plan: [track B](../plans/track-b-sim-control.md), sections "Next: the agent packages" and "Handoff: what to do next"

## Outcome
Completed since the [last checkpoint](2026-12-16-125130-pc-nick-track-b-demo-chain-final-alarm.md): size of each error (tip, feedback lag, noise) in log and viewer, checked against the truth; line warning of track Q
in log and viewer; 12 reference surfaces instead of 2; new recording of the double-tip scene with the panel; hooks for an instrument in the runner; test of the demo chain at settings chosen by track Q's loop.
Not started in code: the agent packages (a) tune, (b) report, (c) judgement. Their design is on the track page.

## Decisions and findings
- Users, 13:15 and 14:20, relayed by Hack_Supervisor: the live scene of the video is the double tip; radius option (a) not needed; Nanosurf still of track Q for 10 s after the live part; all five agent ideas are to be built.
- The score's `noise_nm` reads 2 to 5 times too high as a statement about noise when edges are scanned fast. The panel uses `copilot/mcp/budget.py`. Failed on the way: robust spread of the pass difference, also on flat pixels only (floor
  0.06 nm from the lag on rough ground).
- Tuned settings up to about 11 Hz leave alarm, second-tip check and score intact; at 20 Hz the tracker rejects lines on blunt tips.

## Evidence and validation
Run on PC Nick 2026-12-16 with the code of this checkpoint: `copilot.mcp.demo --selfcheck`, `copilot.mcp.demo --selfcheck-real`: all checks passed. `copilot.viewer --selfcheck` passed on the code before the runner hooks (viewer unchanged since).
Tables: `results/track_b/error_budget_600_623.txt`, `double_tip_demo_400_423.txt`, `tuned_chain_check.txt` (needs `tune_settings.py`, not committed by track Q at this point; the stored script was only checked for syntax after its header was added).
`demo_seeds_500_547_model_v3.txt` was made with 2 reference surfaces: its grades change by about 0.02, its events do not.
Newest run: PC Nick, external data folder, `mcp_agent_runs/n1_double_3` (`video_40s.mp4`, `stills`). Backup scene `n1_blunt`.
Not run with model_v3: sparse bench, 1000-scan bench, self-checks of the three false-alarm benches.

## Working state at checkpoint
`main`, committed and pushed with this checkpoint. No process of track B runs. Untracked files of track Q (`copilot/quality/tune_settings.py`, `results/track_q/tune_report.*`) are in the same working copy: leave them alone.

## Handoff
Initial command for the next session:

```text
You are track B (simulator, speed control, viewer, agent demo) on PC Nick and continue the cleared session Nick-B-Sim_Continue2.
Run git pull, then /kb-resume. Then read knowledge_base/plans/track-b-sim-control.md, sections "Next: the agent packages" and "Handoff: what to do next", and knowledge_base/sessions/2026-12-16-141525-pc-nick-track-b-agent-packages-before-clear.md.
Send Hack_Supervisor one line that the new track B session Nick-B-Sim_Continue3 is ready, and tell Nick--Quality_Continue2 (track Q) and Tim-SimuScan the new name. Ask track Q whether copilot/quality/tune_settings.py is committed.
Then build the agent packages in this order: (a) the agent tunes before the scan, (b) the agent writes the report at the end, (c) the agent judges at the alarm whether the damage matters for the stated measurement. If tune_settings.py is not committed yet, start with (b).
Goal: tonight one complete run with Claude Code (free-text goal, tuning, supervision, decision, report) with video and stills; the final rehearsal is Thursday morning, the recording Thursday 08:00 to 10:00.
You have my standing approval to commit your own files and to pull, merge and push main. Not for force-push or publishing.
```
