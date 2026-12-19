# Competition cheat sheet: Universal SEM Metrology

Server: https://virtual-sem-hackathon.bracara-photonics.com
- Guide: `/guide?competition=universal-sem-metrology`
- API reference: `/docs` (OpenAPI: `/v1/openapi.json`)
- Leaderboard: `/leaderboard?competition=universal-sem-metrology`
- Browser viewer: `/?remote`
- Python client: `pip install "semtwin[mcp,gym] @ git+https://github.com/daguiam/semtwin-hackathon"`
- Auth: header `X-API-Key`. Env vars the client reads: `SEMTWIN_URL`, `SEMTWIN_KEY`. One key per person, never shared.

## This competition, verified against the live API (2026-12-14)

Snapshot of all 16 challenge descriptions: [`challenges.json`](challenges.json). Human checklist: [`CHALLENGES.md`](CHALLENGES.md). Target table: `src/microscopy/challenges.py`.

- **All 16 challenges are `measure`.** Specimens: `soimems`, `photonic`, `asic`, `metalens` (all four exist in the sandbox).
  There are no align or locate challenges: align and locate are stages inside every measure run.
- Each one: **1 attempt, `restart: false`**, budget **600 s wall clock / 180 actions**, no dose term, `t_ref = 500 s`,
  tolerance 1-4 % relative. Two answers are dimensionless ratios (`um-pic-grating-duty`, `um-pic-cladding`).
- Start state: stage far from target, severe column misalignment (gun 4 % transmission), defocus, tilt ~0.5 rad,
  scan rotation, `res = 512x384`. Every auto procedure is locked, and so is `misalign`.
- Recreate that start in the sandbox: `challenges.apply_challenge_start(inst, id)` (public `start.controls` + `misalign`).
- **Why there is no veto gate:** with one attempt a wrong answer scores 0, and so does not answering.
  The `-100 * (attempt - 1)` penalty only hits a *later correct* attempt, which can't happen here.
  So the orchestrator always submits a valid answer before `SUBMIT_DEADLINE_S`; confidence only decides when to stop refining.
- **Ground truth:** the server never gives it ("The server does not show the ground truth").
  Align truth: in the sandbox, after `misalign`, `autoSource/autoLens/autoStigCentre/autoFocus/autoStig` restore the correct values.
  Locate and measure truth: hand labels on recorded fixtures, plus synthetic scenes in `FakeInstrument`.
  Don't use `/samples/*` or `/designer/*`: organiser tools, and the rules forbid hunting for challenge files.
- Readouts `panel` has alignment meters, e.g. `apMeta: "Wobble image swing ≈ 11.1 px · aim for 0"`,
  `scMeta: "Image shift on stigmating ≈ 1.4 px per modulation"`, `gunMeta: "Transmitted beam current 4 %"`. Parsed by `instrument.panel`.
- `/image` is always 768 x 1024, even at a reduced scan `res` (lower res is upsampled).
- **Team limit: 4 operators per team** (`/v1/info` `team_size`). Keys can't be shared, so at most 4 sandboxes.
- A sandbox `set()` + `act()` counts as writes in the ledger just like a scored run: practise within 180 actions.

## Scoring (default; each challenge can override, read `scoring` in `GET /v1/challenges/{id}`)

```
score = 1000 · q · exp(−t/t_ref) · exp(−charge/dose_ref) − 50·touch_alarms − 100·(attempt−1)
```
- q = answer quality, 0.5 (at tolerance) to 1 (exact). This competition: t_ref = 500 s.
- t = **wall clock** by default (thinking time counts!). Some challenges use `timing: "simulated"`.
- Wrong submit = 0 for that attempt, +1 attempt, +1 action. Give up = 0, no restart.
- Team score = best operator per challenge, summed.
- Budgets per run: time, dose (C), writes (set/act/submit; `wait` is free), attempts.

## Challenge types

| Type | Submit | Accepted when |
|---|---|---|
| locate | `submit(x=, y=)` stage metres | within tolerance, target in view, ≥15 px, **sharp** |
| align | `submit()` no fields | astigmatism, aperture, stig-centre errors below limits + source aligned |
| measure | `submit(value=)` SI units | relative error within tolerance |

Server only says `correct` or a vague reason ("not at the target", "target not sharp", "column not aligned", "value out of tolerance").

## Sandbox vs scored

| | Sandbox | Scored run |
|---|---|---|
| Score | none | one run per operator per challenge (resumable) |
| Specimens | mems, cpu, insect, dielectric, tpp, pic, optics, resist, **soimems, photonic, asic, metalens**; seed 1–999999 | fixed |
| Dust/debris | all present | challenge-set, default 0 |
| Auto functions | all available | **locked**: autoFocus, autoStig, autoContrast, autoBrightness, autoCB, autoLens, autoStigCentre, autoSource |
| Idle close | 900 s | — |

Start state is usually pumped + beam on, but some challenges start vented/beam off: check `vacuum` and `beam` readouts first.

## Limits

- 20 req/s per key, burst 40. 429 → honour `Retry-After`. 503 busy/capacity → wait `Retry-After`, retry.
- 2 open sessions per operator (1 sandbox max). `wait` ≤ 60 s.
- No sandbox reset endpoint: `DELETE /v1/sessions/{sid}` then `POST /v1/sessions`.

## Imaging geometry

- Image: uint16, shape (768, 1024) [row, col] at every scan `res`. Centre pixel (u=512, v=384).
- `hfw = 0.127 / mag` (m), `pixel = hfw / 1024`. Readouts give `hfw` and `pixel` directly: prefer those.
- +stageX moves content right, +stageY moves content down. To centre pixel (u, v) at srot=0, no tilt:
  `ΔstageX = −(u − 512)·pixel`, `ΔstageY = −(v − 384)·pixel`.
- Stage range ±6e-4 m. Wait `frameTime + 0.05` after a change before trusting an image (`Session.acquire()` does this).

## Safety

- Readout `touchAlarm` = stage too close to lens: −50 each. Watch `stage.wd` vs `wdMin`.
- Control names vary: always read `GET /v1/sessions/{sid}/schema` at start. Stigmator control keys aren't documented: discover from schema.

## Controls found in the sandbox (from `scripts/smoke.py` → `runs/schema.json`)

Read `runs/schema.json` for units/min/max. Likely meanings (verify before relying on them):

| Group | Keys |
|---|---|
| Focus / stig | `focus` (m), `stigX`, `stigY`, `wobble`, `wobbleTV`, `wamp` |
| Align-challenge targets | aperture `apX`, `apY`; gun shift `gsX`, `gsY`; gun tilt `gtX`, `gtY`; `xover` |
| Beam / optics | `hv`, `spot`, `bias`, `bdOn` (beam deceleration?), `bsX`, `bsY` (beam shift) |
| Image | `mag`, `contrast`, `brightness`, `detector`, `dwell`, `res`, `srot`, `tvScan`, `tvres`, `reduced`, `rsize` |
| Stage | `stageX`, `stageY`, `wd`, `tilt`, `rot`, `fastMove` |
| Vacuum | `lowVac`, `pres` |
| Sandbox only | `specimen`, `seed`, `coat` |

Default sandbox state (mems, seed 7): mag 300, pixel 413 nm, focus 11.2 mm, wdMin 3 mm, frameTime 1.3 s.
