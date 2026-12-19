"""Block `bundler`: replaces `from skillkit import ...` by the source of skillkit.py, so each delivered skill is one
self-contained file."""
from __future__ import annotations

import re
from pathlib import Path

from . import bus

KIT = Path(__file__).with_name("skillkit.py")
# a parenthesised import may span several lines, and a backslash continues a line: both are removed whole
_IMPORT = re.compile(r"^[ \t]*(from\s+(skillfactory\.)?skillkit\s+import\s+(\([^)]*\)[^\n]*|(?:[^\n]*\\\n)*[^\n]*)"
                     r"|import\s+(skillfactory\.)?skillkit[^\n]*)$", re.M)


def bundle(src: str, emit: bool = True) -> str:
    out = src
    if _IMPORT.search(src):
        block = "# ---- skillkit (inlined) ----\n" + KIT.read_text() + "\n# ---- end of skillkit ----\n"
        first = [True]

        def repl(_m):
            if first[0]:
                first[0] = False
                return block
            return ""
        out = _IMPORT.sub(repl, src)
    if emit:
        bus.emit("bundler", "evaluator", "skill_file", lines=out.count("\n") + 1)
    return out
