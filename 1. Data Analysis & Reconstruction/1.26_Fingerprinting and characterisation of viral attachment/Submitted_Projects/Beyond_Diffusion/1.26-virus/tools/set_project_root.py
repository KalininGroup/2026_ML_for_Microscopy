"""Point the shipped code at your own local project folder.

All absolute paths in the original scripts were machine-specific. In this repository every such path was
mechanically replaced by the placeholder  C:\\PROJECT_ROOT  (JSON-escaped variants inside notebooks:
C:\\\\PROJECT_ROOT, C:\\\\\\\\PROJECT_ROOT, forward-slash variant C:/PROJECT_ROOT).

Expected layout under PROJECT_ROOT (the original working layout):

    PROJECT_ROOT/
        SARS2_surface_dynamics_hackathon/   <- organizer-provided data (NOT in this repository)
        cleaning/                           <- copy of code/cleaning/
        fingerprint/                        <- copy of code/fingerprint/
        cleaned_data/                       <- written by the pipeline
        viral_fingerprint_downsampling.ipynb (optional, code/original_notebooks/)

Usage (run from anywhere; it edits files in place under --code-dir, so work on a COPY of the repository):

    python tools/set_project_root.py --root D:\\my\\project_root --code-dir <copy of code/> [--dry-run]

It only rewrites text files (.py, .ipynb, .md, .txt, .json) and prints every file it changes.
"""
import argparse
import re
from pathlib import Path

PLACEHOLDER = "PROJECT_ROOT"
EXT = {".py", ".ipynb", ".md", ".txt", ".json"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="your real project root, e.g. D:\\\\work\\\\Micro")
    ap.add_argument("--code-dir", required=True, help="folder whose files should be rewritten (a copy of code/)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    root = a.root.rstrip("\\/")
    rx_win = re.compile(r"C:(\\+)" + PLACEHOLDER)
    rx_fwd = re.compile(r"C:/" + PLACEHOLDER)

    def repl_win(m: re.Match) -> str:
        n = len(m.group(1))           # number of backslashes used by the escaping level (1, 2 or 4)
        return root.replace("\\", "\\" * n)

    changed = 0
    for p in Path(a.code_dir).rglob("*"):
        if not p.is_file() or p.suffix.lower() not in EXT:
            continue
        t = p.read_text(encoding="utf-8")
        t2 = rx_fwd.sub(root.replace("\\", "/"), rx_win.sub(repl_win, t))
        if t2 != t:
            changed += 1
            print(("[dry-run] " if a.dry_run else "") + "rewrite", p)
            if not a.dry_run:
                p.write_text(t2, encoding="utf-8")
    print(f"{changed} file(s) {'would be ' if a.dry_run else ''}changed")


if __name__ == "__main__":
    main()
