"""WP08 ui_builder bake-off: generate replay-viewer candidates across model families.

Same prompt for every condition (auto + three families from the live roster, WP01),
3 trials each; every candidate saved to runs/viewer_bakeoff/. All calls through Router.

    .venv\\Scripts\\python.exe scripts\\viewer_bakeoff.py
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autopilot import config  # noqa: E402
from autopilot.ledger import Ledger  # noqa: E402
from autopilot.router import Router  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

# The account plan rejects pinned Fireworks open models (403: only the router ids
# `auto`/`nexus` and Claude/GPT models are included), so the across-families bake-off
# is run on the router: every trial is `auto`, and the ledger records which model
# family actually served it. Trial 3+ set reasoning_effort low because glm-5p3
# otherwise burned the whole token cap on reasoning and returned empty content.
CONDITIONS = {"auto": "auto"}

SPEC = """Build ONE self-contained HTML file, `viewer/index.html`, that replays a flight-recorder ledger.

Ledger format: newline-delimited JSON, one object per row, with fields:
ts (unix seconds), run_id, board, seed, step, kind ("labour" | "judgement" | "no-model"),
role, requested_model, served_model, prompt_tokens, completion_tokens, latency_ms,
cost_usd (number or null), command (object for instrument commands, or a short string label
for model steps), gate ("allowed" | "blocked: <reason>" | null), score_before, score_after,
note.

Requirements (each is checked):
1. Loads a ledger .jsonl with no console errors. Support drag-and-drop of a .jsonl file onto
   the page AND expose a global function `window.loadLedgerText(text)` that parses the same
   text and renders it (so automated tests can inject the ledger without a drag event).
2. Timeline of steps, coloured by step kind (labour / judgement / no-model).
3. Per-model table: calls, prompt+completion tokens, latency, cost when present (null costs
   must not be shown as $0; show "n/a" or similar).
4. Score before and after for each flight (rows with score_before / score_after).
5. Blocked commands are visible with their reason (gate starts with "blocked").
6. Readable at 1280 px AND at 390 px viewport width (responsive layout, no horizontal overflow).
7. ZERO external network requests: no CDN, no web fonts, no external images or scripts.
   Everything inline in one file.
8. Colour is not the only signal: kinds and statuses also have text labels or shapes.

Return the complete file inside ONE ```html code block. Keep the whole file under 500
lines. No explanations outside the code."""


def extract_html(text: str) -> str | None:
    m = re.search(r"```(?:html)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"```(?:html)?\s*\n(.*)", text, re.DOTALL)
    if m and "<html" in m.group(1).lower():
        return m.group(1).strip()
    if "<html" in text.lower() or "<!doctype html" in text.lower():
        return text.strip()
    return None


def main() -> int:
    config.api_key()
    out_dir = REPO / "runs" / "viewer_bakeoff"
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(REPO / "runs" / "evals" / "ledger-ui-builder.jsonl")
    router = Router(ledger, run_id="ui-bakeoff")
    messages = [
        {"role": "system", "content": "You build single-file, dependency-free HTML tools."},
        {"role": "user", "content": SPEC},
    ]
    import os
    start = int(os.environ.get("BAKEOFF_START", "0"))
    for name, model in CONDITIONS.items():
        for trial in range(start, start + 6):
            t0 = time.time()
            try:
                r = router.call("ui_builder", messages, board="viewer-bakeoff",
                                label=f"ui:{name}:t{trial}", model=model)
                html = extract_html(r.text)
            except Exception as err:  # record and continue; a failed call is a failed trial
                print(f"{name} t{trial}: ERROR {type(err).__name__}: {err}")
                continue
            if html:
                path = out_dir / f"{name}-t{trial}.html"
                path.write_text(html, encoding="utf-8")
                print(f"{name} t{trial}: ok served={r.served_model} {len(html)} bytes {time.time()-t0:.0f}s -> {path.name}")
            else:
                print(f"{name} t{trial}: NO HTML ({len(r.text)} chars) served={r.served_model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
