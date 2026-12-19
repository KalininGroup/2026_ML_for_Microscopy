# Agent cassettes

Recorded Messages API responses, replayed with `ReplayLLM` (offline, free, deterministic).

- `demo-scripted-*.json`: written by `ScriptedLLM` (hand-made tool sequence). Not Claude output, used for
  demos, tests and the dashboard example only.
- Real recordings: `--mode agent --record-cassette src/microscopy/orchestrator/cassettes/claude-<cid>-<date>.json`.
  Commit good ones (small: images are in the requests, not the responses) so others can replay them.

Replay only works on the same instrument state the recording saw (same challenge, seed and source).
After an instrument or tool change, re-record.
