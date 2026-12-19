# instrument: microscope wrapper + offline twin

Owner: Brendan

## Goal
Every other module talks to the microscope through this. It must be fast (rate limit, retries), honest
(ledger of time, requests, writes, dose, touch alarms) and have an offline twin good enough that work done
on `FakeInstrument` transfers to the real server.

## Interface (do not break without telling everyone)
```python
inst = connect(specimen="asic", seed=1)          # sandbox; connect(challenge=cid) for scored (orchestrator only)
img, ro = inst.acquire()                         # uint16 (768, 1024), readouts dict
inst.set(**controls); inst.act(name); inst.wait(s); inst.move_to(x, y)
inst.readouts(); inst.controls(); inst.state(); inst.schema()
inst.ledger.{requests, writes, images, dose_est_C, touch_alarms, elapsed_s}
FakeInstrument.for_challenge(cid, seed, scored=True)   # synthetic scene, same API
FakeInstrument.from_fixture("fixtures/asic/1")         # recorded sandbox frames
```
Files: `client.py` (Instrument, Ledger, connect), `fake.py` (FakeSession physics), `scene.py`, `synthetic.py`,
`fixtures.py` + `scripts/record.py` / `pack_fixtures.py` / `fetch_fixtures.py`, `panel.py` (parse the meters).

## May call
`semtwin` client (only here), numpy/scipy.

## Metric
- Fake fidelity: the same baseline gives similar harness numbers on `--source fake`, `--source fixtures` and `--source live`.
- Wrapper overhead per request; zero unexpected touch alarms.

## Baseline (2026-12-14)
- Full scripted pipeline on fake: 73 requests, 35 writes, 32 images per challenge (budget 180 writes).
- `LIVE_S_PER_REQUEST = 1.5` in config.py, measured live 2026-12-15 (set ~0.7 s, acquire ~2.15 s, 1 case on a loaded
  server). So the fake pipeline's 70 requests is ~105 s live, not 17.5 s. Re-measure when the server is quiet.

## Retries (a busy server never ends a run)
- 429 / 503 (`busy`, `capacity`, `rate_limited`) are resent with no attempt limit, after Retry-After. So are network
  errors and 502/504, except `act` (resent only if the connection was never made).
- Calls give up at `config.RETRY_UNTIL_S` (= SUBMIT_DEADLINE_S, local elapsed) and raise: the stage fails soft and
  `finalize` still runs. `submit` keeps trying until `SUBMIT_RETRY_UNTIL_S`. `connect()` retries for `CONNECT_RETRY_S`.
- Ledger: `retries`, `stalled_s`; each non-429 retry is a `retry` trace event.

## Open items
- Record more fixture seeds (`scripts/record.py --seeds 2 3`), upload with `scripts/pack_fixtures.py --upload`.
- Geometry with scan rotation / stage rotation / tilt is unverified (`imaging/geometry.py` raises on srot != 0).

## Rules that apply to everyone
- Microscope access only through `microscopy.instrument.Instrument`. Units SI.
- Never `submit`, `start` a scored challenge or `give_up`. Sandbox only. 1 sandbox per person: `connect()` closes your old one, so never run two things against the live API at once.
- Never print or commit `.env` / keys.
- Don't tune on holdout seeds (seed % 5 == 0). The harness skips them unless `--include-holdout`.
- PR = harness numbers before/after (template asks for them). `uv run pytest` and `uv run ruff check` green.

## Papers/notes
