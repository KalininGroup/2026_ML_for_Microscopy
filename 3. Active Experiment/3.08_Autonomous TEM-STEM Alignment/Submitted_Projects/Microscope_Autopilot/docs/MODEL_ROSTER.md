# Model roster

## Principle

Different model families are good at different work. This project does not assume which; it **measures** and records it. Each role in `config/roles.toml` starts on `auto` (Nexus Auto chooses). A role is pinned to a specific model only when a bake-off below shows that model wins for that role.

Nothing in this file may name a model id that did not come from the live model list (WP01). The families available through the account are unknown until that list is read.

## Roles

| Role | Kind | What it does | How a winner is judged |
| --- | --- | --- | --- |
| `skill_writer` | labour | Writes candidate skill code | Share of candidates that run and score above baseline, per 1,000 output tokens |
| `skill_fixer` | labour | Repairs code from errors or weak scores | Share of repairs that raise the score |
| `physics_planner` | judgement | Chooses the alignment strategy | Best final score reached by strategies it proposed |
| `reviewer` | judgement | Checks rules and writes the explanation | Rule violations caught in a seeded test set |
| `triage` | labour | Labels tiles or series fast | Agreement with labelled development data |
| `vision_judge` | judgement | Looks at an image when numbers are not enough | Agreement with known truth on twin images |
| `ui_builder` | labour | Builds the replay viewer | Viewer checklist below |
| `writer` | judgement | Drafts README and summaries | Franco's edit |

## Bake-off procedure

1. Pick the role and a fixed task with a numeric check.
2. Run the same prompt through `Router.call(role, messages, model=<id>)` for `auto` and for at least three ids from **different families** in the live list. Three trials each.
3. Record a table here: model, trials, pass rate or score, tokens, latency. The ledger file name goes next to the table.
4. Pin the role only if one model is clearly better; otherwise leave `auto`.

## Viewer checklist (for the `ui_builder` bake-off)

Each candidate is one self-contained HTML file that loads a ledger `.jsonl`. One point each:

1. Loads the sample ledger with no console errors.
2. Timeline of steps, coloured by step kind.
3. Per-model table: calls, tokens, latency, cost when present.
4. Score before and after for each flight.
5. Blocked commands are visible with their reason.
6. Readable at 1280 px and at 390 px width.
7. No external network requests.
8. Colour is not the only signal (labels or shapes too).

Check items 1, 6 and 7 by script where possible; record the rest by reading the file.

## Live roster

Read from `client.models.list()` on the Fireworks OpenAI-compatible endpoint (`https://api.fireworks.ai/inference/v1`) by `scripts/smoke_nexus.py`, **2026-12-16 07:42 EST**. 62 ids: 23 model ids (`accounts/fireworks/models/...`), 37 router/serving variants (`accounts/fireworks/routers/...`, including `-flex`, `-spot`, `-ultrafast`, `-us` variants), plus `auto` and `firerouter/auto`.

Model families (chat-capable, non-embedding/reranking):

| Family | Model ids (account path) |
| --- | --- |
| deepseek | `deepseek-v4p1-flash`, `deepseek-v4p1-flash-1017`, `deepseek-v4p1-flash-1214` |
| ember | `ember-1` |
| glm | `glm-5p3`, `glm-5p3-flash` |
| gpt-oss | `gpt-oss-120b` |
| hunyuan | `hy4-flash` |
| inkling | `inkling`, `inkling-2-mini`, `inkling-2-small` |
| kimi | `kimi-k3`, `kimi-k3p1-pro` |
| minimax | `minimax-m3`, `minimax-m3p1-flash` |
| muse-spark | `muse-spark-open` |
| nemotron | `nemotron-3-ultra-nvfp4`, `nemotron-lightning-3p5-30b-a3b` |
| qwen | `qwen3p8-2p4t-a95b`, `qwen3p8-max`, `qwen4-max` |
| rune | `rune` |

(Embedding/reranking ids not usable for chat: `qwen3-embedding-8b`, `qwen3-reranker-8b`.)

**Effort setting:** the documented chat-completions field is `reasoning_effort`, accepting string values like `"low"`, `"medium"`, `"high"` ([docs](https://docs.fireworks.ai/guides/reasoning)). Confirmed live 2026-12-16: accepted both as a top-level kwarg and inside `extra_body` on `auto` (probe ledger `scratchpad probe.jsonl`, served `deepseek-v4p1-flash-1214-ultrafast`, no error).

**Image input on `auto`:** works. Sent a 96x96 PNG from the mock scope as a `data:` URI `image_url` in an OpenAI-style content list; the model described the image correctly (222 prompt / 183 completion tokens, same probe run).

**Smoke test (WP01):** `scripts/smoke_nexus.py` — requested `auto`, served `deepseek-v4p1-flash-1214-ultrafast`, 37 prompt / 13 completion tokens, 3313 ms. Ledger: `runs/smoke-nexus.jsonl`.

**Prices:** `config/prices.toml`, source <https://docs.fireworks.ai/serverless/pricing> (Standard tier, read 2026-12-16). No price is published for `auto` itself; cost is computed per served model after routing. `rune` bills input only; `gpt-oss-120b` uses the unlisted-model size tier ($1.20/1M input and output).

## Bake-off results

### ui_builder (WP08, 2026-12-16)

**Constraint found live:** this account's Nexus plan rejects pinned Fireworks open
models — `403: Your Nexus plan includes the Nexus router (firerouter, nexus or auto)
and Claude and GPT models`. So the bake-off's "same prompt through ≥3 ids from
different families" could not be run as designed. Every trial was routed through
`auto`; the ledger records which model family served each turn. `nexus` is the same
router under a second name (both served `deepseek-v4p1-flash-1214-ultrafast` on a
probe; no `gpt-oss-120b`, bare or prefixed, was reachable — 404).

15 trials on `auto` (same prompt each time), ledger
`runs/evals/ledger-ui-builder.jsonl`:

| Condition (all `auto`) | Trials | Valid HTML produced | Static checklist 10/10 |
| --- | --- | --- | --- |
| served `deepseek-v4p1-flash-1214-ultrafast` | 8 | 5 (t6, t7, t8, t10, t11) | 5 |
| served `glm-5p3` | 7 | 1 (t4) | 1 |

- Tokens: 6,468 prompt / 158,715 completion; cost USD 0.3980 (prices from `config/prices.toml`).
- 9 of 15 trials returned **empty content** (reasoning tokens hit the
  `max_tokens` cap before any visible output; the role cap was raised 8192 -> 16384
  and `reasoning_effort=low` set between attempts, which is why later trials
  succeeded).
- Winner: **`auto-t7`** (served deepseek), kept as `viewer/index.html`. Verified by
  static inspection + Node syntax check of the inline script (see `docs/RESULTS.md`);
  the browser check needs a browser selection only Franco can make.
- Verdict: no pinning possible on this plan; `auto` stays, and the `ui_builder` role
  keeps `reasoning_effort = "low"`.
