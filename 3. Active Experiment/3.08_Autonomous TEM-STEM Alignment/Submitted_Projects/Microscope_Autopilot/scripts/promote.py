"""Promote a foundry winner to submissions/ and score it with the kit's evaluate.py (WP04/WP05).

    .venv\\Scripts\\python.exe scripts\\promote.py --board tem-focus-stig --leaderboard <path> \\
        --out submissions/tem_align.py --seeds 1-10 [--doc submissions/tem_align.md]

Copies the best candidate, static-checks it again, runs evaluate.py on the given
seeds (output saved under runs/), and (with --doc) asks the reviewer role to write
the plain-language explanation. Model calls go through Router.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autopilot import config  # noqa: E402
from autopilot.foundry import static_check  # noqa: E402
from autopilot.ledger import Ledger  # noqa: E402
from autopilot.router import Router  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CHALLENGE = REPO / "vendor" / "TEM-view-hackathon-2026" / "challenges" / "02-auto-alignment"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True)
    ap.add_argument("--leaderboard", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--doc", default=None)
    ap.add_argument("--task-brief", default=None, help="extra plain-language context for the reviewer")
    args = ap.parse_args()

    import json

    data = json.loads(Path(args.leaderboard).read_text(encoding="utf-8"))
    best = data["best"]
    if not best:
        print("no scored candidate in the leaderboard; nothing to promote")
        return 1
    code = Path(best["path"]).read_text(encoding="utf-8")
    ok, errors = static_check.check(code)
    if not ok:
        print("static check FAILED on the winner; refusing to promote:", errors)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(code, encoding="utf-8")
    print(f"promoted {best['id']} ({best['strategy']}, mean {best['mean_score']} over {data['seeds']}) -> {out}")

    result_path = REPO / "runs" / f"evaluate-{out.stem}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    cmd = [sys.executable, str(CHALLENGE / "evaluate.py"), str(out), "--seeds", args.seeds,
           "--out", str(result_path)]
    print("running:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(REPO), text=True)
    print("evaluate.py exit:", proc.returncode, "| episodes:", result_path)

    if args.doc:
        config.api_key()
        ledger = Ledger(REPO / "runs" / f"ledger-review-{out.stem}.jsonl")
        router = Router(ledger, run_id=f"review-{out.stem}")
        result = router.call(
            "reviewer",
            [
                {"role": "system", "content": "You review alignment code and explain it to microscopists."},
                {"role": "user", "content": (
                    f"Board: {args.board}.\n{args.task_brief or ''}\n\nThe winning submission file:\n"
                    f"```python\n{code}\n```\n\n"
                    "1) Check it against the challenge rules (allowed imports only: numpy, scipy, "
                    "scikit-image, torch, jax, math; no file/network/process access; no hidden-value "
                    "calls; acquisition budget respected). 2) Write a plain-language explanation "
                    "(half a page max): the physical reasoning, the order of corrections and why, "
                    "and the limits. Return the explanation as markdown, no code block around it."
                )},
            ],
            board=args.board, label=f"review:{out.stem}",
        )
        Path(args.doc).write_text(result.text.strip() + "\n", encoding="utf-8")
        print(f"reviewer explanation written to {args.doc} (served {result.served_model})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
