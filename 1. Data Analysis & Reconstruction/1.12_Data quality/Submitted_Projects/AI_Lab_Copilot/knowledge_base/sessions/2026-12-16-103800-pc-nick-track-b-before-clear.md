# Session: PC Nick, track B: false-alarm runs, tip break, live tip and new viewer layout, handoff before clearing

- Checkpoint: 2026-12-16T10:38:00+01:00
- Tool: Claude Code (session `Nick-B-Sim_Continue`)
- Task / plan: [track B](../plans/track-b-sim-control.md), section "Handoff: what to do next"

## Outcome
Completed: 1000-scan repeat with two further alarms, sparse comparison, benches on track A's new default, mid-line tip break
(20 scans plus twins), `tip_map` record, live tip maps of track T in the demo log, demo scene with a double tip, tip error and
tip removal, viewer layout A with the page "check against the truth".
Partial: layout A is new. Self-checks pass and the stills of one trial session were looked at; no video of it yet.

## Decisions and findings
All numbers and their limits are on the [track page](../plans/track-b-sim-control.md). Short:
- model_v2 cuts false alarms on our loop (26.0 -> 5.2 %); on sparse samples it misses more (+6.9 points).
- On the demo scene model_v2 finds 15 of 24 tip changes, model_v1 24 of 24.
- No part of the chain shows a double tip today; two routes run until 18:00 (track T, session Tim-SimuScan).
- Failed approach: removing the tip with one map per stretch between tip events. The alarm comes late, so good lines would
  be corrected with a blunt tip. Now every 16-line block uses its own map.
- User, 2026-12-16: standing approval for push and pull of `main` in this repo; do not ask again. Not covered: force-push, public repo.

## Evidence and validation
Run on PC Nick on 2026-12-16 with the code of this checkpoint: `copilot.viewer --selfcheck`, `copilot.viewer.tip_compare`,
`copilot.e2e` print "all checks passed". Two label texts of the truth page were shortened after that run.
`copilot.mcp.demo --selfcheck-real` fails with model_v2 (event at line 500 instead of soon after 200); expected until track A's next alarm.
Trial session and stills: PC Nick, external data folder, `layout_trial` (seed 0, `COPILOT_TIP_MODEL=v1`, fixed rule decides).

## Working state at checkpoint
`main`, committed and pushed with this checkpoint. No process of track B runs. `results/track_b/` holds the tables.

## Handoff
Next concrete action: the numbered list on the track page, first item first.
