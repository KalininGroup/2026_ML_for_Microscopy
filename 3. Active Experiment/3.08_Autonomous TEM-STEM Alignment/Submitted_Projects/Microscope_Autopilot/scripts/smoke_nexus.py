"""One routed model call through the live API, plus the model list. WP01.

Prints requested model, served model, tokens, latency. Never prints the key.
Run: .venv\\Scripts\\python.exe scripts\\smoke_nexus.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autopilot import config  # noqa: E402
from autopilot.ledger import Ledger  # noqa: E402
from autopilot.router import Router  # noqa: E402


def main() -> int:
    try:
        config.api_key()
    except RuntimeError as err:
        print(f"NOT RUN: {err}")
        return 1

    out = Path("runs") / "smoke-nexus.jsonl"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        out.unlink()
    router = Router(Ledger(out), run_id="smoke")

    result = router.call(
        "skill_writer",
        [{"role": "user", "content": "Reply with the single word: connected"}],
        board="smoke",
        label="wp01 smoke",
    )
    print(json.dumps({
        "requested_model": result.requested_model,
        "served_model": result.served_model,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "latency_ms": result.latency_ms,
        "ledger": str(out),
    }, indent=2))

    models = sorted(m.id for m in router.client.models.list())
    print(f"model list ({len(models)} ids):")
    for mid in models:
        print(f"  {mid}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
