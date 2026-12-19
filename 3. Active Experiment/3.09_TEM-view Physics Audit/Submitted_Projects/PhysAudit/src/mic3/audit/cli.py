"""Command-line twin of the MCP tools (same gate, same code paths) for scripted campaigns and the notebook.

    python -m mic3.audit.cli register campaign/specs/h01.json
    python -m mic3.audit.cli sweep <hypothesis_id> [--points 0 1]
    python -m mic3.audit.cli oracle <hypothesis_id> [--points 0] [--preset quick]
    python -m mic3.audit.cli report <hypothesis_id> --title ... --impact ...
    python -m mic3.audit.cli list
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mic3.audit.hypothesis import Registry


def _print(d) -> None:
    print(json.dumps(d, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mic3.audit.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("spec", type=Path)
    s = sub.add_parser("sweep")
    s.add_argument("hid")
    s.add_argument("--points", type=int, nargs="*")
    o = sub.add_parser("oracle")
    o.add_argument("hid")
    o.add_argument("--points", type=int, nargs="*")
    o.add_argument("--preset", default="quick")
    o.add_argument("--overrides", type=json.loads, default=None)
    rp = sub.add_parser("report")
    rp.add_argument("hid")
    rp.add_argument("--title", required=True)
    rp.add_argument("--impact", required=True)
    rp.add_argument("--fix", default="")
    rp.add_argument("--evidence", default="")
    sub.add_parser("list")
    a = ap.parse_args(argv)

    from mic3 import mcp_server as M  # same tool implementations as the MCP server

    if a.cmd == "register":
        _print(M.register_hypothesis(json.loads(a.spec.read_text(encoding="utf-8"))))
    elif a.cmd == "sweep":
        _print(M.run_audit_sweep(a.hid, a.points))
    elif a.cmd == "oracle":
        _print(M.run_abtem_oracle(a.hid, a.points, a.preset, a.overrides))
    elif a.cmd == "report":
        _print(M.emit_finding_report(a.hid, a.title, a.impact, a.fix, a.evidence))
    elif a.cmd == "list":
        _print(Registry().list())
    return 0


if __name__ == "__main__":
    sys.exit(main())
