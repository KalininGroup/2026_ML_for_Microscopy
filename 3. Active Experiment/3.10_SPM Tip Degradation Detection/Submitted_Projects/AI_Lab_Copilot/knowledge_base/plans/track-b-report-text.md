# Track B: text for the report, files for the public repo

Updated: 2026-12-16 16:10 (session Nick-B-Sim_Continue3). Draft, not yet read by the users. Users, 16:00, through Hack_Supervisor: the finding goes into a small section of the
report and into the voice track, not as a picture; seed 6 and 55 s accepted for now, may change until Thursday morning. Numbers: `results/track_b/judgement_36_runs.txt`,
run `p3_double`; background in [track B](track-b-sim-control.md).

## Text (about half a page)
**An AI agent that runs the scan.** The operator states the goal in plain words; Claude Code does the rest through seven tools (MCP). Before the scan it
tunes speed and gains on a test patch. In the recorded run the estimated image error there fell from 0.133 to 0.093 nm, and the time per scan from 176 to
107 s. During the scan it waits for the tip alarm. It can then have early lines scanned again with the present tip: if the same objects come back
doubled or wider, the tip is the cause. It decides whether to exchange the tip, gives its reason, and at the end writes a report that says which lines
can be used. Every number in the report is compared with the records of the session. The scan never depends on the agent: without an answer it goes on by itself.

**Does its judgement add anything to a threshold?** We gave it three goals (measure widths, only heights, only count) with a blunt and with a double tip, in
six simulated scenes each, 36 runs. In every case it decided the same way in all six scenes: for a blunt tip it exchanged only when widths were wanted; for a double tip it
exchanged for widths and counting, and kept the tip for heights. Compared with the true surface, 30 of 36 decisions are right if the ghost objects of a
double tip count as errors. The other six are all "double tip, only heights", where the agent argued that the real objects keep their height and the
ghosts can be left out. That is true for at least 98 % of the real objects; with this reading, which we examined only after the runs, all 36 are right. A
fixed threshold on our quality score reaches at most 24 of 36 in the first reading and 30 in the second, even with the best threshold
for each goal picked afterwards. The reason: the right action depends on the goal. A blunt tip ruins widths, but not heights or counts, while a double tip
also ruins a count; our score rates the blunt tip lower, so no single threshold can keep the blunt tip and exchange the double one.

**Limits.** Simulation and one kind of sample only; one language model. The recorded scene was chosen because the whole chain works on it. The six test scenes were
taken from those in which the second tip is found before the agent has to decide (10 of 12 scenes examined), so the test measures the judgement, not the detection.

## Voice track (two sentences)
"The same damaged tip, three different goals: the agent exchanges a blunt tip when we want to measure widths, and keeps it when we only need heights or a count. In 36 simulated
runs it was right in at least 30, while a fixed quality threshold reached 24 under the same strict count, even with the best threshold picked afterwards."

**Who does what, one sentence (accepted by the users, 19:00):** "Claude Code runs this session through our MCP server: it tunes, asks for evidence, decides and writes the report.
The measuring and the alarms are our software. The microscope is simulated; an adapter for Nanosurf instruments is in the same server, complete but untested on hardware."
Wording for the adapter everywhere: "complete, untested on hardware".

## Files for the public repo
Not on the allowlist yet; that needs the users' yes. All paths are committed.

**Program (track B):** `copilot/__init__.py`, `copilot/contracts.py`, `copilot/e2e.py`, `copilot/sim/`, `copilot/samples/`, `copilot/log/`, `copilot/viewer/`, `copilot/mcp/`,
`copilot/control/__init__.py`, `copilot/control/speed.py`, `copilot/control/bench.py`.

**Evidence:** `results/track_b/judgement.py`, `judgement_page.py`, `judgement_36_runs.txt`, `judgement_page.png`, `double_tip_demo.py`, `double_tip_demo_400_423.txt`,
`error_budget_check.py`, `error_budget_600_623.txt`, `tuned_chain_check.py`, `tuned_chain_check.txt`, `demo_seeds_500_547_model_v3.txt`, `c1_speed_vs_error.csv`, `c1_speed_vs_error.png`.

**Needed by the demo, owned by other tracks** (found by following the imports; their owners clear them): `copilot/detect/` (`tip_event.py`, `segment_tip.py`, `model_v3.npz`; a self-check also loads
`model_v1.npz`), `copilot/features/`, `copilot/tracker/`, `copilot/doubletip/`, `copilot/tip/`, `copilot/official/`, `copilot/learned/` (`data.py`, `infer.py`, `radius.py`, `tip_map.py`, `tipnet.py`,
`models/t3_doubletip.pt`), `copilot/quality/` (`line_check.py`, `metrics.py`, `score.py`, `segments.py`, `tune_settings.py`). `copilot/quality/line_level.py` is **not** needed.

**Leave out:** `copilot/control/false_alarms*.py` and the `c1b_*`, `live_tip_*`, `demo_seeds_300_323_*`, `damage_kinds.py`, `midline_page.py` files in `results/track_b/` (older alarm models or side tests),
unless a number from them is used in the report.

**To change before publishing** (not done: the chain is frozen until the users answer):
- `copilot/samples/silicon.py` line 3 names a knowledge-base page: the leak scan would stop on it.
- Machine names or the private runs folder in `copilot/mcp/nanosurf_world.py` line 35 and `results/track_b/judgement.py` line 6.
- Comments that say "track A", "track Q" in contracts, control, `mcp`, `samples/tip_break.py`, `viewer/tip_compare.py`: harmless, but unclear to outside readers.
- The raw runs (36 sessions, transcripts) are not in the repo, so `judgement.py` cannot be rerun from the public repo. The runner script `judgement.ps1` holds paths of PC Nick and would need a clean version.
