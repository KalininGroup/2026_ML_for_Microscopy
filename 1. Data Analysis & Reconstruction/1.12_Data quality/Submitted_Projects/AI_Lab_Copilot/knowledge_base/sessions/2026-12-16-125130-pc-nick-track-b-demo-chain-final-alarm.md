# Session: PC Nick, track B: demo chain complete with the final alarm and the double tip, paused for regrouping

- Checkpoint: 2026-12-16T12:51:30+01:00
- Tool: Claude Code (session `Nick-B-Sim_Continue2`)
- Task / plan: [track B](../plans/track-b-sim-control.md), section "Handoff: what to do next"

## Outcome
Completed: truth page in the viewer's self-check; image error with a fair reference; decision after the new tip is measured; marker with the
agent's first suggestion; second-tip check in tracker, quality, hold and viewer; benches on track A's new detector arguments; scene rule with
model_v3 (48 of 48); page for the mid-line tip break; videos of a set length; two runs with Claude Code and their 40 s videos.
Not started because of the users' pause: the small open points listed on the track page.

## Decisions and findings
- A hold right at the alarm hides the main idea of the video: the agent exchanges the tip before the first picture of the new one.
- The damage kind of the tip alarm is not usable on the demo scene (track A); the demo no longer reads it.
- Removing any tip already improves the image (1.32 -> 0.74 nm with a fresh tip), so gains are quoted against "fresh tip removed".
- The double tip's tip error of 0.11 nm depends on the true second apex having the assumed shape ([limits](../../results/doubletip/limits.md)).

## Evidence and validation
Run on PC Nick 2026-12-16 with model_v3: `copilot.mcp.demo --selfcheck-real`, `copilot.mcp.demo --selfcheck`, `copilot.viewer --selfcheck`, `copilot.e2e`: all
checks passed. The viewer's check (n) fails when other jobs use the whole CPU (too few redraws); it passes otherwise.
Self-checks of the three false-alarm benches passed with model_v2, not run with model_v3.
Tables: `results/track_b/demo_seeds_500_547_model_v3.txt`, `double_tip_demo_400_423.txt`, `live_tip_seeds_300_323.txt`.
Runs, videos, stills: PC Nick, external data folder, `mcp_agent_runs/n1_double`, `n1_blunt`.

## Working state at checkpoint
`main`, committed and pushed with this checkpoint. No process of track B runs.

## Handoff
Next concrete action: wait for the new supervisor. Then item 2 of the handoff, first the tip radius.
