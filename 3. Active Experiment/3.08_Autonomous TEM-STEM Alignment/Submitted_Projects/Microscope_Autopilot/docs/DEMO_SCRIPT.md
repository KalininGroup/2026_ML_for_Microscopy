# Demo script (2 minutes) — Franco reads and records this himself

Camera: screen recording + your own voice. No AI-generated video or voice (Fireworks
disqualifies them). Every number you say out loud must be in `docs/RESULTS.md`.

## Shot list

1. **(0:00–0:15) The problem.** Say: "Aligning a microscope is most of every session,
   and it burns both beam dose and staff time. Microscope Autopilot writes the
   alignment code itself, tests it on a digital twin, and then flies it with no AI in
   the loop — so the scope is never waiting on a language model."
   Screen: the architecture diagram in `docs/ARCHITECTURE.md`, scrolled to the layers.

2. **(0:15–0:40) The Workshop.** Run the foundry live (or show the recorded run):
   ```
   .venv\Scripts\python.exe scripts\run_foundry.py --board tem-focus-stig --seeds 1-3 --strategies 2 --candidates 1 --rounds 1
   ```
   Point at the terminal as planner / writer / fixer rows stream into the ledger.
   Say: "Cheap models do the writing in parallel; a careful model picks the strategy.
   Every call is logged: which model, how many tokens, what it cost."

3. **(0:40–1:05) The flight.** Show `viewer/index.html` with `viewer/sample.jsonl`
   dropped in. Point at the timeline: model steps coloured by kind, the flight's
   no-model steps, score before and after, and the blocked commands the safety gate
   refused. Say: "The winning skill runs alone against the instrument — plain numpy,
   no model calls — inside hard limits. Anything out of range is blocked before it
   reaches the scope."

4. **(1:05–1:25) The results.** Open `docs/RESULTS.md`. Read the challenge-2 table
   (baseline vs our submission) and the routed-vs-pinned table. Say the actual
   numbers and where they came from: "Same task, same seeds — routing to Nexus Auto
   versus pinning one model everywhere."

5. **(1:25–2:00) The point.** Say: "The ledger makes AI-operated instruments
   auditable: which model touched which step, what it cost, and what the gate
   refused. Cheap models do the bulk of the work; expensive ones only where they
   earn it. That's the difference between an AI demo and something a core facility
   can actually run." Screen: the per-model cost table in the viewer.

## Before recording

- Re-run anything you want live and confirm the numbers on screen match
  `docs/RESULTS.md`.
- Keep the viewer window at a comfortable zoom; the layout is responsive down to
  390 px if you want a phone-framed segment.
- If the live foundry call is slow that day, use the recorded run's ledger
  (`runs/foundry/.../leaderboard.json`) and say "recorded earlier".
