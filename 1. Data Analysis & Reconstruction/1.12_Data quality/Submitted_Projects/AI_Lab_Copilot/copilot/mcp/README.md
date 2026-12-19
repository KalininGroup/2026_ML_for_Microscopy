# AI-Lab Copilot as an MCP server

A lab agent (for example Claude Code) supervises a running AFM scan through seven tools: `set_goal`,
`tune_settings`, `wait_for_event`, `get_status`, `act`, `get_report_facts`, `save_report`. The scan is a separate process that never depends on the agent.

| File | Role |
| --- | --- |
| `runner.py` | Scan process: steps the world, writes the logs, obeys the command file, holds after a tip event or quality alarm |
| `server.py` | MCP server (stdio): reads the logs, appends to the command file |
| `tuning.py` | The tuning step before the scan: `copilot.quality.tune_settings` on a test patch; result in `tuning.json` |
| `evidence.py` | `act` kind `rescan`: early lines scanned again with the tip of now and compared |
| `report.py` | Facts for the report from the logs, check of the numbers in the agent's text, `report.md` |
| `real.py` | The real parts (`--brain real`), their demo scene, and the table over seeds |
| `demo.py` | Demo scan, rule baseline, self-check |
| `check_real.py` | Self-check with the real parts |

They share one session folder: `scan_000.jsonl`, `scan_001.jsonl`, ... (a tip exchange starts the next) and
`commands.jsonl`. Commands, limits and log entries are described at the top of `runner.py`.

**Hold.** After a tip event or a new quality alarm the scan waits before the next line. `continue`, `exchange_tip` and
`stop` end the hold; changing goal, speed or gains does not. Without a decision the default applies after `--hold`
seconds (120): `continue`, or `stop` with `--default-action stop`. The tip is never exchanged by default.
With `--decide-after 64` the scan goes on for 64 lines after a tip event, so that the new tip and its quality are measured
before it holds (or until a quality alarm, if that comes first); default 0, hold at once.
`--tip-after double` gives the demo scan a double tip instead of a blunt one; `--tip-model model_v1.npz` chooses another tip alarm
than the one in use (also for `--selfcheck-real`).

**Before the scan.** With `--wait-start 180` the scan holds before line 0 and the agent chooses the settings: `tune_settings` with the
largest image error it accepts, `act` `set_speed` and `set_gains`, then `continue`. The tuning scans a test patch of the same
kind of sample, never the area of the scan, and stays below 11 lines per second. A constant speed set this way replaces the speed planner.

**Evidence.** After a tip event the agent can have early lines scanned again (`act` `rescan`, once per decision). The tip tracker, the
score and the image never see these lines. Limits: simulation and demo scene only, no sideways drift.

**Reasons.** `suggest`, `continue`, `exchange_tip` and `stop` take one sentence for the operator; it is logged and shown.

**Report.** `get_report_facts` gives settings, events, decisions, error sizes before and after the change and the line ranges before,
shortly before and after it, all from the logs. `save_report` returns the numbers of the text that the facts do not hold, so that the agent
can correct them; it cannot tell a right number in the wrong place. The viewer shows the tuning as first and the report as last page.

**Second tip.** The check needs at least four doubled, isolated, sharp objects. It raises an event of kind `double_tip` and dates the change
back to the first doubled line. Measured are the shift and the height difference of the second tip; its shape is assumed (sharp).
Limits: `results/doubletip/limits.md`. Whole chain over 24 seeds: `results/track_b/double_tip_demo_400_423.txt`.

The scan itself is always simulated. Who judges it is chosen with `--brain`; `get_status` names the sources.

| | `--brain oracle` (default) | `--brain real` |
| --- | --- | --- |
| Tip and events | read from the simulated truth | track A's `TipTracker`, plus the check for a second tip (`copilot.doubletip`) |
| Quality | placeholder on the true tip | track Q's `quality_score` with the tracker's tip |
| Speed | constant | track B's `SpeedPlanner`, constant speed from a tip event until the new tip is estimated |

## The real parts

**No truth.** They receive the recorded lines and a reduced header (geometry, line rate, setpoint, probe as delivered):
no world object, seed, sample name or simulator parameter. The self-check repeats all their records from the log alone.
Taken as known: the fresh tip and the sample class (twelve reference surfaces from the same generator, other seeds).

**Quality.** Scored are the lines since the last tip event, as track Q does it, from 64 lines on and then every 16 lines.
The alarm compares `combined` (the worse of tip grade and grade within the lines) with the goal. So a tip event holds the
scan first without a number; after `continue`, the alarm comes about 64 lines later if the goal is missed.

**No tip grade** after an event that the tracker calls double tip or debris (its round tip cannot describe them), or with
its fallback radius. `get_status` gives the reason in `tip_state`; after an event there is then no `combined` number.

**The tip grade is an estimate.** After fractures and gradual blunting it is often too good by more than 0.1 (track Q's
test, 7 of 11 and 6 of 12 scans), so `get_status` adds a note. On the demo seed it is not: 0.39 shown, 0.42 with the true tip.

**Demo scene.** Spikes and pillars at 1 nm/px, 512 x 512 px, tip radius 2 to 15 nm at line 200, 3 Hz. The tracker needs
sharp features and is silent before line 103. Of six scene types tried (5 seeds each), this one gave a usable radius
most often. Seed 0 is the demo because the whole chain works on it. How often that happens, at 3 Hz:

- Seeds 300-323 (not used before): event found in 24 of 24, median delay 71 lines, no false event; alarm from the tip
  grade in 19 of 24. 24 scans with a fresh tip: no event.
- The kind named at the event is mostly wrong (0 of 24 right, 11 called double tip or debris). So the first event's kind
  is read again from the tracker's class probabilities, averaged from 32 lines after the event on.
- Other damage on the same surfaces (24 scans each, seeds 400-423). Fracture to a random radius of 10-30 nm: event in 22,
  tip grade in 9. Debris: event in 24, grade withheld throughout in 22, given at some point in 2. Double tip: event in
  only 1 of 24, so a double tip goes unnoticed here.
**Why the planner keeps the line time fixed.** When it may choose the line rate (target error 0.3 to 0.6 nm, scans of 25
to 45 s), two things break: the tracker marks 20 to 90 lines after the tip change as invalid (trace and retrace differ more
than before) and raises false second events, and at a target of 0.35 nm or less track Q's raw-data check fails on raw scans,
because the pixel speed varies. Constant 8 Hz also gives 11 to 45 such invalid lines; 3 Hz gives none.

**Cost per line** (512 px, one thread): planner 10 ms, quality 2.5 ms on average (up to 0.26 s when the tip estimate changes), tracker 2 ms. A whole scan takes 176 s of instrument time, or about 52 s with `--speedup 4`, computing included.

## Run it

Placeholders: `<REPO>` = this repository, `<CONDA_ROOT>` = the conda installation, `<SESSION>` = an absolute path of a
session folder outside the repository. Windows, PowerShell, from `<REPO>`.

1. Register the server once, before Claude Code starts (local scope: the paths differ per PC):

   ```
   claude mcp add --scope local scan-copilot -- "<CONDA_ROOT>\Scripts\conda.exe" run --no-capture-output --cwd "<REPO>" -n microhack python -m copilot.mcp.server --session "<SESSION>"
   ```

   Remove it with `claude mcp remove --scope local scan-copilot`.
2. Start Claude Code in `<REPO>`; `/mcp` should list `scan-copilot` with seven tools.
3. Start the scan in a second terminal (192 lines at 2 Hz; the tip changes at line 86, after about 45 s):

   ```
   conda run --no-capture-output -n microhack python -m copilot.mcp.demo --serve-only --session "<SESSION>"
   ```

   With the real parts (512 lines; tip changes at line 200, event at line 220, alarm at line 283: after about 22 s and
   28 s at this speed-up, plus the hold):

   ```
   conda run --no-capture-output -n microhack python -m copilot.mcp.demo --serve-only --brain real --speedup 4 --session "<SESSION>"
   ```

   A full scene with an agent, with everything the agent can do (6 to 8 min):

   ```
   conda run --no-capture-output -n microhack python -m copilot.mcp.demo --serve-only --brain real --wait-start 180 --decide-after 64 --tip-after double --seed 6 --session "<SESSION>"
   ```

4. Give the agent its task, for example:

   > You supervise an AFM scan through the scan-copilot tools. My goal: a high-quality image, I want to measure the
   > feature sizes. Set the goal, then wait for events. When the scan holds, look at the status and the picture, decide,
   > and tell me in two sentences what you saw and why you decided so. Go on until the session is finished.

   For the second scenario: "My goal: a quick overview, I only want to see where the features are."

For another run, move the old files out of `<SESSION>` (the scan refuses a folder that holds logs) and reconnect the
server with `/mcp`, since it remembers the events it has reported.

Rule baseline (exchange the tip if the quality alarm is on, else continue), same event, no language model:

```
conda run --no-capture-output -n microhack python -m copilot.mcp.demo --rule --goal high-quality
conda run --no-capture-output -n microhack python -m copilot.mcp.demo --rule --goal overview
```

With the real parts: add `--brain real --speedup 4`.

## What was checked about the start command (Windows, 2026-12-15)

- `conda.exe run --no-capture-output ...` works over stdio, also from another folder and a shell without the env;
  only protocol messages reach stdout, and the server exits when the client closes stdin. First answer after 5 to 7 s.
- `cmd /c conda run --no-capture-output ...` works too (where `conda` is on the PATH).
- Without `--no-capture-output` it does not work: conda holds all output back until the server ends.
- Claude Code (headless, `--mcp-config`) ran both scenarios on seed 0 on 2026-12-15: `exchange_tip` for the high-quality goal,
  `continue` for the overview. The `claude mcp add` line itself has not been tested yet.

Self-check (about 40 s; runner, server through `conda run`, scripted client, both scenarios):
`conda run -n microhack python -m copilot.mcp.demo --selfcheck`

Self-check with the real parts (about 60 s, both scenarios, seed 0):
`conda run -n microhack python -m copilot.mcp.demo --selfcheck-real`

Table over seeds (about 2.5 min, 3 processes):
`conda run --no-capture-output -n microhack python -m copilot.mcp.real --seeds 0-23`
