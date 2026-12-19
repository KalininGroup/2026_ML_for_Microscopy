"""Gate on docs/log_c_ml.md. The lab log is a deliverable, so its shape is checked.

Rules are the factual backbone only - not every entry has a failure mode, so that is not forced:
  L1  entries are `## YYYY-MM-DD — <n>. <title>`, numbered contiguously from 1
  L2  every entry cites a run: a `**Command.**` line
  L3  every entry reports numbers or says it did not: `**Metrics.**` or an explicit "not measured"
  L4  no bare "TODO"/"TBD" - an unmeasured number is written as **not measured**, never left blank
"""
import re, sys
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "docs" / "log_c_ml.md"
HEAD = re.compile(r"^## (\d{4}-\d{2}-\d{2}) — (\d+)\. (.+)$", re.M)


def check(text=None):
    text = DOC.read_text() if text is None else text
    heads = list(HEAD.finditer(text))
    errs = []
    if not heads:
        return ["L1: no log entries found"]
    for i, h in enumerate(heads, start=1):                                   # L1
        if int(h.group(2)) != i:
            errs.append(f"L1: entries must be numbered contiguously; got {h.group(2)} at position {i}")
    bounds = [h.start() for h in heads] + [len(text)]
    for i, h in enumerate(heads):
        tag, body = f"entry {h.group(2)}", text[h.end():bounds[i + 1]]
        if "**Command.**" not in body:                                        # L2
            errs.append(f"L2: {tag} cites no **Command.**")
        if "**Metrics" not in body and "not measured" not in body:            # L3
            errs.append(f"L3: {tag} reports no **Metrics.** and does not say 'not measured'")
        for bad in ("TODO", "TBD", "???"):                                    # L4
            if bad in body:
                errs.append(f"L4: {tag} contains a bare {bad}; write 'not measured' instead")
    return errs


def main():
    errs = check()
    if errs:
        print(f"log gate: {len(errs)} problem(s)")
        for e in errs:
            print("  -", e)
        return 1
    print(f"log gate: ok ({len(HEAD.findall(DOC.read_text()))} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
