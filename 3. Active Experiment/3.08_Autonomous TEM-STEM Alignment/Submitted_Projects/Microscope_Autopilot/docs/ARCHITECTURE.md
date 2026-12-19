# Architecture

## What this is

Microscope Autopilot is infrastructure for running microscopes with AI at a known cost.
It has two modes.

- **Workshop (offline, no clock).** Many model calls write, test and repair *skills*: small pieces of plain code that align, focus or survey an instrument. Candidates are scored on a digital twin, the best one wins, and its reasoning is reviewed.
- **Flight (live, on the clock).** The winning skill runs alone against the instrument. No model is called inside the control loop, so it is fast, repeatable, and allowed by challenge rules that forbid model calls at run time.

Routing is the point: cheap, fast models do the bulk writing and repair; careful models make the few decisions that matter; and the ledger shows which model did which step and what it cost.

## Who it is for

A microscopy core facility or lab that wants automation but cannot justify sending every step to the most expensive model, and cannot let a language model drive hardware unsupervised.

## Layers

```
            docs / viewer / results tables
                       ^
                       | reads
+----------------------+----------------------+
|              Flight recorder (ledger)       |   src/autopilot/ledger.py
+----------------------+----------------------+
        ^ every model call        ^ every instrument command
        |                         |
+-------+--------+        +-------+---------+
| Router client  |        | Flight controller|  src/autopilot/flight.py
| router.py      |        +-------+---------+
+-------+--------+                |
        |                  +------+-------+
   Nexus Auto              | Safety gate  |      src/autopilot/safety.py
   (model id "auto")       +------+-------+
        ^                         |
        |                  +------+-------+
+-------+--------+         | Instrument   |      src/autopilot/instruments/
| Skill foundry  |-------->| adapters     |      mock, tem (TEM-view), sem (Virtual SEM)
| (Workshop)     | skills  +--------------+
+----------------+
```

| Part | Path | State in this scaffold |
| --- | --- | --- |
| Ledger (flight recorder) | `src/autopilot/ledger.py` | Working, tested |
| Router client | `src/autopilot/router.py` | Working with a fake client in tests; **not yet run against the live API** |
| Roles and prices | `config/roles.toml`, `config/prices.toml` (optional) | Roles present, all `auto`; no price table |
| Safety gate | `src/autopilot/safety.py` | Working, tested |
| Flight controller | `src/autopilot/flight.py` | Working, tested on the mock |
| Instrument interface | `src/autopilot/instruments/base.py` | Working |
| Mock microscope | `src/autopilot/instruments/mock.py` | Working toy, not physics |
| TEM-view adapter | `src/autopilot/instruments/tem.py` | **Untested**, written from the README |
| Baseline skill | `src/autopilot/skills/focus.py` | Working on the mock |
| Skill foundry | `src/autopilot/foundry/` | To build (WP03) |
| Evaluation harness | `src/autopilot/evals/` | To build (WP07) |
| Replay viewer | `viewer/` | To build (WP08) |
| Survey mosaic and tile triage | `src/autopilot/survey/` | To build (WP09) |
| Virtual SEM adapter | `src/autopilot/instruments/sem.py` | To build (WP10), needs Franco's key |

## Step kinds

Every ledger row has a `kind`:

- `labour`: high-volume model work (write a candidate, repair from an error, label a tile).
- `judgement`: low-volume, careful model work (choose the strategy, review the winner, write the explanation).
- `no-model`: instrument commands and skill execution.

The headline figures come from counting these: how much of the work was labour, which models served it, and how the score moved.

## Skill foundry (Workshop)

1. `physics_planner` (judgement) reads the board rules and proposes 2 to 4 strategies.
2. `skill_writer` (labour) writes several candidate skills per strategy, in parallel.
3. The sandbox runner executes each candidate in a **subprocess with a timeout** against development seeds using the board's own scorer, and captures score, acquisitions used, wall time and any traceback.
4. `skill_fixer` (labour) gets the failing output or the weak score and returns a repaired version. Repeat for a fixed number of rounds.
5. The best candidate by mean score, then by acquisitions used, is promoted to `skills/`.
6. `reviewer` (judgement) checks the winner against the board rules (imports, no hidden values, budget) and writes the plain-language explanation of why it works.

Generated code is untrusted: run it only in the subprocess runner, with a static check first that rejects imports outside the allowed list and any file, network or process access.

## Safety gate

The gate sits between any caller and the instrument. Limits are data (`Limit(lo, hi, max_step)` per knob). Unknown knobs, out-of-range values, oversized steps, non-finite numbers and over-budget acquisitions are refused and logged with the reason. A blocked command never reaches the instrument (tested).

## Evaluation

Same task, same seeds, three conditions for the Workshop:

1. routed (`auto` everywhere),
2. one small model pinned for every role,
3. one large model pinned for every role.

Report best score reached, model calls, tokens, wall time, and cost only if a sourced price table exists. The pinned ids come from the live model list. This table is the central result; see `docs/BUILD_PLAN.md` WP07.

## What is deliberately out of scope

Real hardware, patient or clinical data, and any claim about savings that was not measured here.
