"""Gate on docs/decisions.md. Run by pytest and by CI; fails the build on a malformed entry.

Documentation discipline only survives if it is checked. The rules are deliberately few:
  G1  every entry is `## D-nnn — title`, ids unique and contiguous from 001
  G2  every entry has an attribution line `*YYYY-MM-DD · owner · status*`
  G3  status is `active`, `reversed`, or `superseded by D-nnn` pointing at an existing entry
  G4  every entry carries **Decision.** and **Why.** and **If wrong.**
      (the third is the one people skip, and it is the one that makes the log worth keeping)
"""
import re, sys
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "docs" / "decisions.md"
HEAD = re.compile(r"^## D-(\d{3}) — (.+)$", re.M)
ATTR = re.compile(r"^\*(\d{4}-\d{2}-\d{2}) · ([^·]+) · (.+?)\*$", re.M)
SUPER = re.compile(r"^superseded by D-(\d{3})$")


def check(text=None):
    text = DOC.read_text() if text is None else text
    heads = list(HEAD.finditer(text))
    errs, ids = [], [h.group(1) for h in heads]

    if not heads:
        return ["G1: no decision entries found"]
    for i, want in enumerate(ids, start=1):                                  # G1
        if want != f"{i:03d}":
            errs.append(f"G1: ids must run contiguously from 001; got D-{want} at position {i}")
    if len(set(ids)) != len(ids):
        errs.append("G1: duplicate decision ids")

    bounds = [h.start() for h in heads] + [len(text)]
    for i, h in enumerate(heads):
        did, body = f"D-{h.group(1)}", text[h.end():bounds[i + 1]]
        attr = ATTR.search(body)
        if not attr:                                                         # G2
            errs.append(f"G2: {did} has no `*date · owner · status*` line")
        else:
            status = attr.group(3).strip()                                   # G3
            m = SUPER.match(status)
            if status not in ("active", "reversed") and not m:
                errs.append(f"G3: {did} status {status!r} is not active/reversed/superseded by D-nnn")
            elif m and m.group(1) not in ids:
                errs.append(f"G3: {did} is superseded by D-{m.group(1)}, which does not exist")
        for need in ("**Decision.**", "**Why.**", "**If wrong.**"):           # G4
            if need not in body:
                errs.append(f"G4: {did} is missing {need}")
    return errs


def main():
    errs = check()
    if errs:
        print(f"decisions gate: {len(errs)} problem(s)")
        for e in errs:
            print("  -", e)
        return 1
    print(f"decisions gate: ok ({len(HEAD.findall(DOC.read_text()))} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
