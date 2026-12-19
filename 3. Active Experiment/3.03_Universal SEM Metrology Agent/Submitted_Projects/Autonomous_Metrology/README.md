# Microscopy hackathon: Universal SEM Metrology

Autonomous agent for a virtual SEM: **align → locate → measure**, then one submission per challenge.
All 16 challenges are `measure`, one attempt each, no restart. Wrong answer = 0 points (same as no answer), score decays with wall time: `1000·q·exp(−t/500 s)`.

**Read first:** [`docs/COMPETITION.md`](docs/COMPETITION.md) (rules, scoring, API, image geometry on one page).

## Quick start (about 10 min)

1. Install [uv](https://docs.astral.sh/uv/): `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Clone this repo and `cd` into it
3. Install everything (Python 3.12 is fetched automatically): `uv sync`
4. Get **your own** API key. Keys are per person: never share or commit them.
   - Team: **boat-crew-2**. Run this with your own name (letters, digits, `-`, `_`):
     ```bash
     uv run python scripts/register.py --team boat-crew-2 --operator <your-name> --team-code cbI7Cg3--ZdegjVe
     ```
   - The team code lets anyone join our team: keep this repo **private**.
   - Operator names already taken: `brendan`. Pick a different one (a taken name gives `409 name_taken`).
   - This writes `SEMTWIN_URL` and `SEMTWIN_KEY` to `.env` (git-ignored).
   - Already have a key? `cp .env.example .env` and paste it in.
5. Check it works: `uv run python scripts/smoke.py` → ends with `OK: you're connected.`, saves `runs/smoke.png` and `runs/schema.json` (full control list).
6. Run tests: `uv run pytest`

> Only **1 sandbox per person**. `smoke.py` / `connect()` closes your old sandbox automatically, including one open in the browser viewer.

## Links

| What | URL |
|---|---|
| Competition guide | https://virtual-sem-hackathon.bracara-photonics.com/guide?competition=universal-sem-metrology |
| API docs | https://virtual-sem-hackathon.bracara-photonics.com/docs |
| Leaderboard | https://virtual-sem-hackathon.bracara-photonics.com/leaderboard?competition=universal-sem-metrology |
| Browser viewer | https://virtual-sem-hackathon.bracara-photonics.com/?remote |
| Python client source | https://github.com/daguiam/semtwin-hackathon |

## Modules (`src/microscopy/`)

Each module has a `TASK.md`: goal, exact interface, what it may call, metric, baseline numbers.

| # | Package | Job | Owner | Needs API key |
|---|---------|-----|-------|---|
| 1 | [`instrument/`](src/microscopy/instrument/TASK.md) | Wrapper (rate limit, ledger, touch guard), FakeInstrument, fixtures | Brendan | yes |
| 2 | [`align/`](src/microscopy/align/TASK.md) | Startup, gun/aperture/stig, autofocus | Langa Lunga | yes |
| 3 | [`locate/`](src/microscopy/locate/TASK.md) | Search the stage, centre the target | Langa Lunga | (same key) |
| 4 | [`measure/`](src/microscopy/measure/TASK.md) | Edges, sub-pixel fit, px → SI, one value + confidence | Ahadu Mengesha | yes |
| 5 | [`orchestrator/`](src/microscopy/orchestrator/TASK.md) | Pipeline, deadline, single submit path, Claude agent | Brendan | yes |
| 6 | [`harness/`](src/microscopy/harness/TASK.md) | Benchmarks: accuracy, time, dose, expected score | Varrun Prakash | yes |
| 7 | [`dashboard/`](src/microscopy/dashboard/TASK.md) | Live/replay view of the trace, presentation | Angelina Ju | no (offline) |
| 8 | [`fixtures/`](fixtures/README.md) | Ground-truth labels for recorded data, fake-vs-real checks | Chloe Kirk | no (offline) |
| 9 | [`segment/`](segmentation/README.md) | Fine-tuned SAM: label structures in an image (trial model: soimems; full training: [guide](segmentation/TRAINING.md)) | Varrun Prakash | no (recording: yes) |

API keys (the team limit is 4): Brendan, Langa, Ahadu, Varrun.

Shared: `imaging/` (sharpness, px→m, preprocessing), `trace.py` (JSONL every module emits to),
`scoring.py` (real scoring formula), `challenges.py` (the 16 targets), `config.py` (all tunable numbers).

### Contracts (so we can work in parallel)

- Talk to the microscope **only** through `microscopy.instrument.Instrument` (never the raw `semtwin` session).
- Every stage has the same signature: `solve(inst, briefing) -> Result` (see `src/microscopy/types.py`).
- `Result.answer`: `{}` (align), `{"x", "y"}` metres (locate), `{"value"}` SI (measure, the one that is submitted).
- `Result.confidence` is P(correct), 0–1. A live run **always** submits a valid answer before the deadline
  (wrong = no answer = 0); confidence decides when to stop refining, and the harness checks its calibration.
- `align.ensure_imaging()` and `align.autofocus()` are shared: locate, measure and the agent call them.
- Emit to the trace with `trace.emit(module, action, params, confidence=, why=)`. The dashboard reads only the trace.

## How to work on your module

1. `git switch main && git pull && uv sync`
2. `git switch -c <module>/<idea>` (e.g. `align/gun-tilt`)
3. Read your `src/microscopy/<module>/TASK.md`
4. Baseline numbers, offline (no key, 1 min):
   `uv run python -m microscopy.harness --module <module> --seeds 1 2 3`
5. Iterate offline on `--source fake`, then `--source fixtures` (recorded sandbox data), then **your own** sandbox:
   `--source live --specimens <s> --seeds 1` (sequential, one sandbox per person)
6. `uv run pytest && uv run ruff check src tests scripts`
7. Open a PR to `main` with before/after harness numbers (the template asks for them)

### Offline data (fixtures)

- `fixtures/mini/` is committed: small, works out of the box.
- Full recordings: `uv run python scripts/fetch_fixtures.py` (GitHub release `fixtures`, needs `gh auth login`).
- Record more from your sandbox: `uv run python scripts/record.py --specimens asic --seeds 2` (holdout seeds warn).
- Label a target for locate/measure truth: `uv run python scripts/label.py fixtures/asic/1 um-asic-m4-width`.

### Run the whole thing

```bash
uv run python -m microscopy.orchestrator --challenge um-asic-pad --source fake               # offline
uv run python -m microscopy.orchestrator --challenge um-asic-pad --seed 1                    # your sandbox, dry run
uv run python -m microscopy.orchestrator --challenge um-asic-pad --source fake --mode agent  # Claude decides
uv run streamlit run src/microscopy/dashboard/app.py                                         # watch any run
```

Scored runs need `--live --i-mean-it` and two y/N prompts. Agree as a team before anyone does that.

### Claude agent (human in the loop)

`--mode agent` lets Claude (`claude-opus-5-5`, effort `low` by default) pick the next action; the modules are its
tools and make every number (Claude cannot submit a value no tool measured). A human approves the proposal, and
a live submit still needs the y/N confirm. Refusal, API error or timeout falls back to the scripted pipeline.
Credentials:

```bash
ant auth login   # or set ANTHROPIC_API_KEY (+ ANTHROPIC_WORKSPACE_ID if the key spans workspaces) in .env
```

If Claude Code warns that its own `/login` is expiring or has ended, run `/login` there first. Otherwise
Claude Code can switch to this sign-in without asking, which sends the conversation to the Console
organization and bills it there. Save Claude's responses with `--record-cassette`; replay offline with
`--replay-cassette` (free). Tests that call the real API are marked `llm`: `uv run pytest -m llm`.

### Minimal usage

```python
from microscopy.instrument import connect
from microscopy.instrument.fake import FakeInstrument

inst = connect(specimen="asic", seed=7)                    # sandbox (closes your old one)
# inst = FakeInstrument.for_challenge("um-asic-pad", seed=7)  # same API, offline
img, ro = inst.acquire()                  # uint16 (768, 1024), readouts dict
inst.set(focus=ro["focus"] + 1e-6)        # controls are SI units
print(inst.ledger.requests, inst.ledger.dose_est_C, inst.ledger.touch_alarms)
inst.s.close()
```

Challenge specimens: `soimems, photonic, asic, metalens` (4 challenges each). The sandbox has more
(`runs/schema.json` after `smoke.py`). Holdout seeds: `seed % 5 == 0`. Don't tune on them.

## Team rules

- **Do not start scored challenges casually.** One run per person per challenge, and wall-clock time counts from `start`. Practise in the sandbox.
- Work on a branch per module, open a PR to `main` with harness numbers, keep `uv run pytest` and ruff green.
- Never call `submit`, `start` on a scored challenge, or `give_up` from code or the browser unless the team agreed.
- One sandbox per person, and `connect()` closes your old one. Never run two things against the live API at once.
- Put big outputs (images, logs) in `runs/`. It is git-ignored.
- Add a dependency with `uv add <pkg>` and commit `pyproject.toml` + `uv.lock` together.
