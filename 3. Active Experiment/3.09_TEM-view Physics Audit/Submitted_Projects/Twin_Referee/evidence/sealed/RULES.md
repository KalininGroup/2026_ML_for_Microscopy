# Rules for the sealed rounds (written before playing)

- Eight rounds. The computer picked each fault with operating-system randomness; about one round in four has none.
- The agent is Claude (Opus 5.5), working in a Claude chat. It uses only the referee's MCP tools. It wrote the list of 25
  possible faults, so it knows what kinds of fault exist, but not which one is in a round.
- Budget: 16 experiments per round. The standard audit uses 37.
- One report per round. A round counts as right if the agent accuses a law the fault is meant to break and no law it is not
  meant to break, or accuses nothing when nothing was planted or the fault is one of the four no law should catch.
- The answers are opened once, after all eight reports are in. Their fingerprints are in fingerprints.json.
