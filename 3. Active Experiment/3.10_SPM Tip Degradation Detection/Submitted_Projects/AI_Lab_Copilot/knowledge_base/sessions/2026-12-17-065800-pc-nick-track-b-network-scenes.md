# Session: PC Nick, track B: free-shape network passed the gate, network scene videos

- Checkpoint: 2026-12-17T06:58:00+01:00
- Tool: Claude Code (session `Nick-B-Sim_Continue4`)
- Task / plan: [track B](../plans/track-b-sim-control.md), sections "Morning of 2026-12-17" and "Night of 2026-12-16 to 17"

## Outcome
Night: ten lopsided recordings ranked by a rule fixed before them; six scene videos of 35 s (scan view and truth page, users' decision) in `video/scenes/`.
Morning: the free-shape network t13 passed the gate set before its results; six scenes recorded again with it, two qualify and are pushed (`h24_net`, `h21_net`).

## Decisions and findings
- Gate and ranking rules: `results/track_b/tip_gate.py`, `rank_lopsided.py` (shape rule for network runs added before those runs).
- The agent's decision varies between recordings of the same kind (kept 9 of 17); claims of a fixed decision hold only for the 36-run test.
- Separate pieces drawn by the network stay in the picture (ToBeAnounced: 48 real, 4 false in 810 maps).
- Video pages: `--times` sets single page times; the rescanned lines are now shown as far as they fit.

## Evidence and validation
Run on PC Nick: `tip_gate.py` (both arms), `rank_lopsided.py` (17 runs), `net_gpu_cpu.py` on n24, `copilot.viewer --selfcheck` (06:55), `copilot.mcp.live_tip`, `copilot.mcp.demo --selfcheck-real` (00:5x, CPU): all passed.
Videos looked at as frame sheets, not watched in full.

## Working state at checkpoint
`main` pushed. Untracked, not mine: `copilot/learned/models/t13_free_shape.pt` (supervisor), `video/sketches/*`. No job of track B running.

## Handoff
Users choose classical or network version and the scene; then only what GrillMe_New or the users ask. Possible later: second-apex network in the double-tip tour recording (about 45 min).
