"""Build the public copy of this project (the folder that goes to GitHub).

    usage: python scripts/09_make_public_copy.py [--out public_copy]

What the copy holds: the code, the skills, the prompts, the per-task analysis, three figures and the text records.
What it leaves out or changes:
- external/ (the organisers' kit and the EDMORE twin; EDMORE contains AutoScript wheels that may not be redistributed)
- images, arrays and the data dumps of the writers' own experiments in results/
  (only text records, the writers' experiment scripts and the progress.png plots are copied)
- the results of the agents' tool calls in *.tools.jsonl (they can quote the licensed AutoScript client);
  the calls themselves are kept
- absolute paths of our server, replaced by <repo> and <home>
- working notes in Japanese (docs/*.md in Japanese) and submission/ (working files of the write-up, slides and video)
The original folder is not changed.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TOP_FILES = ["README.md", "pyproject.toml", "requirements-env.txt", "run_parallel.sh"]
CODE_DIRS = ["skills", "scripts", "factory", "snapshots", "docs/analysis", "docs/figures"]
SINGLE_FILES = ["docs/miro_original.md", "docs/README_working_notes_1218.md"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}
SKIP_DIRS = ["snapshots/1218_factory_v1/docs", "results/figs/gui"]      # hand-off notes in Japanese; screenshots
TEXT_SUFFIXES = {".md", ".py", ".json", ".jsonl", ".csv", ".txt", ".log", ".sh", ".toml"}
KEEP_IMAGES = {"progress.png", "05_progress.png"}

GITIGNORE = "# secrets\n.env\n__pycache__/\n*.egg-info/\n.venv/\n# the organisers' kit and twin are not part of this repository\nexternal/\n"


def replacements():
    """Strings of our server that the public copy should not show, most specific first."""
    home = Path.home()
    return [(str(ROOT), "<repo>"),
            (str(ROOT).replace("/", "-").replace(".", "-").replace("_", "-"), "<project>"),
            (str(home), "<home>"),
            (home.name, "<user>"),
            ("/" + home.parts[1] if len(home.parts) > 2 else "\0", "<fs>")]


WINDOWS_HOME = re.compile(r"(Users(?:\\\\|\\|/))[^\\/\s\"']+")      # C:\Users\<user> from the first-day laptop


def clean_text(text, swaps):
    for old, new in swaps:
        text = text.replace(old, new)
    return WINDOWS_HOME.sub(lambda m: m.group(1) + "<user>", text)


def without_tool_results(text):
    """A tool log has one JSON object per line; a line with "result" is what the tool returned. Drop those."""
    kept = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if "result" not in row:
            kept.append(json.dumps(row, ensure_ascii=False))
    return "\n".join(kept) + ("\n" if kept else "")


def wanted(rel):
    if SKIP_PARTS & set(rel.parts) or any(str(rel).startswith(d + "/") for d in SKIP_DIRS):
        return False
    if "lab" in rel.parts and rel.suffix in {".json", ".jsonl"}:      # data dumps of the writers' own experiments
        return False
    if rel.parts[:2] == ("docs", "figures"):
        return True
    return rel.suffix in TEXT_SUFFIXES or rel.name in KEEP_IMAGES or rel.name == "SHA256SUMS"


def copy_file(rel, out, swaps):
    src, dst = ROOT / rel, out / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix not in TEXT_SUFFIXES and src.name != "SHA256SUMS":
        shutil.copyfile(src, dst)
        return
    text = src.read_text(encoding="utf-8", errors="replace")
    if src.name.endswith(".tools.jsonl"):
        text = without_tool_results(text)
    dst.write_text(clean_text(text, swaps), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="public_copy")
    args = ap.parse_args()
    out = (ROOT / args.out).resolve()
    if out == ROOT or ROOT in out.parents and out.parent != ROOT:
        sys.exit("choose a folder directly inside the project, or outside it")
    for child in (out.iterdir() if out.exists() else []):       # rebuild, but keep the copy's own .git
        if child.name != ".git":
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    out.mkdir(parents=True, exist_ok=True)
    swaps = replacements()

    files = [Path(f) for f in TOP_FILES + SINGLE_FILES]
    for d in CODE_DIRS + ["results"]:
        files += [p.relative_to(ROOT) for p in sorted((ROOT / d).rglob("*")) if p.is_file() and wanted(p.relative_to(ROOT))]
    for rel in files:
        if (ROOT / rel).is_file():
            copy_file(rel, out, swaps)
        else:
            print("missing, skipped:", rel)
    (out / ".gitignore").write_text(GITIGNORE)

    copied = [p for p in out.rglob("*") if p.is_file() and ".git" not in p.relative_to(out).parts]
    total = sum(p.stat().st_size for p in copied)
    print(f"{len(copied)} files, {total / 1e6:.1f} MB -> {out}")
    for p in sorted(copied, key=lambda p: -p.stat().st_size)[:5]:
        print(f"  {p.stat().st_size / 1e6:6.1f} MB  {p.relative_to(out)}")


if __name__ == "__main__":
    main()
