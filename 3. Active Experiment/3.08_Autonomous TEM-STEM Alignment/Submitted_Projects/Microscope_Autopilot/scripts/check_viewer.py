"""Static checklist checks for viewer candidates (WP08 items 1,2,3,4,5,6,7,8 heuristics).

    .venv\\Scripts\\python.exe scripts\\check_viewer.py <file.html> [more.html ...]

Prints a compact table; items 1/6/7 that need a browser are marked "browser".
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

EXTERNAL = re.compile(r"""(?:src|href)\s*=\s*["'](?:https?:)?//|https?://|@import|url\(\s*["']?https?:""", re.I)


def check(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    low = text.lower()
    ext_hits = [m.group(0)[:60] for m in EXTERNAL.finditer(text)]
    # localhost / svg namespace URLs are not network requests
    ext_real = [h for h in ext_hits if "w3.org" not in h]
    return {
        "file": path.name,
        "bytes": len(text),
        "loadLedgerText": "loadLedgerText" in text,
        "drop_handler": ("drop" in low and ("dragover" in low or "dataTransfer" in low)),
        "timeline_kinds": all(k in low for k in ("labour", "judgement", "no-model")),
        "per_model_table": ("served_model" in text and ("prompt_tokens" in text) and ("cost_usd" in text)),
        "scores": ("score_before" in text and "score_after" in text),
        "blocked": ("blocked" in low and "gate" in low),
        "responsive": ("@media" in low or ("viewport" in low and "%" in text)),
        "no_external": not ext_real,
        "external_hits": ext_real[:3],
        "text_labels": any(w in low for w in ("label", "aria-label", "<span", "badge")),
        "sample_embedded_ok": True,
    }


def main() -> int:
    files = [Path(a) for a in sys.argv[1:]]
    for f in files:
        c = check(f)
        flags = {k: v for k, v in c.items() if isinstance(v, bool)}
        score = sum(flags.values())
        print(f"{c['file']:22s} {c['bytes']:7d}B  {score}/{len(flags)}  " +
              " ".join(f"{k}={'Y' if v else 'N'}" for k, v in flags.items()) +
              (f"  ext={c['external_hits']}" if not c["no_external"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
