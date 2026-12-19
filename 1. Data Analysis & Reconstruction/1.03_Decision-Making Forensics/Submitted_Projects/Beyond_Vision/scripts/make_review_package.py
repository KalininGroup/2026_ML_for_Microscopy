"""Build a review package (ZIP + manifest) from the committed state of the repository.

Only files tracked by git are packaged, so raw data, virtual environments, caches and
anything else in .gitignore cannot get in. The script refuses to build from a dirty
working tree, runs the test suite, checks that no protected-label artefact exists,
writes REVIEW_PACKAGE_MANIFEST.md, and verifies the finished archive member by member.

    python scripts/make_review_package.py --round 2
    python scripts/make_review_package.py --round 2 --tag update1   # a later snapshot
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import re
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "REVIEW_PACKAGE_MANIFEST.md"
PACKAGES = ("numpy", "scipy", "pandas", "matplotlib", "scikit-learn", "igor2", "pytest", "dmf")
FORBIDDEN_PREFIX = ("data/", ".venv/", "venv/", ".git/", ".pytest_cache/")
FORBIDDEN_SUFFIX = (".pkl", ".pickle", ".ibw", ".zip", ".npy", ".npz", ".pem", ".key", ".pyc")
MAX_BYTES = 5 * 1024 * 1024
FREEZE_FILES = ("configs/final_eval_frozen.json", "reports/frozen/gpt01_content_models.json")
# Tracked files that are left out of every package because they contain protected labels in derived form.
LABEL_BEARING = ("reports/locked_eval_per_step.json",)
SECRET = re.compile(rb"BEGIN [A-Z ]*PRIVATE KEY|api[_-]?key\s*[=:]\s*['\"][^'\"]{12,}|sk-[A-Za-z0-9]{20,}"
                    rb"|[A-Za-z0-9._%+-]+@(?!anthropic\.com)[A-Za-z0-9-]+\.[A-Za-z]{2,}")
# Addresses that are part of the official notebook's metadata or of package boilerplate are listed, not hidden.


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def review_questions(round_no: int) -> list[str]:
    """Numbered prompts of one round in REVIEW_LOG.md (the round-2 section lists 8 plus supplementary ones)."""
    text = (ROOT / "docs/REVIEW_LOG.md").read_text()
    section = text[text.index(f"## Round {round_no}"):]
    following = re.search(r"^## Round \d", section[10:], flags=re.M)
    section = section[:10 + following.start()] if following else section
    block = section[section.index("**Suggested prompts:**"):]
    block = block[:block.index("\n### ")] if "\n### " in block else block
    questions = re.findall(r"^[ \t]*(\d+)\. (.+)$", block, flags=re.M)
    numbers = [int(n) for n, _ in questions]
    assert numbers and numbers == list(range(1, len(numbers) + 1)), f"no numbered prompts for round {round_no} in REVIEW_LOG.md"
    return [q for _, q in questions]


def freeze_status(rel: str, kind: str) -> str:
    """Whether a freeze record exists and passes dmf.protocol.verify (non-strict; data hashes included)."""
    from dmf import protocol

    if not (ROOT / rel).exists():
        return "absent"
    try:
        record = protocol.verify(ROOT, kind, ROOT / "data")
    except protocol.FreezeError as exc:
        return f"**present but not valid**: {exc}"
    return f"present and valid (sealed {record['created']}, authorised by {record['authorisation']['decision']})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=4)
    ap.add_argument("--tag", default="", help="suffix for a later snapshot of the same round")
    ap.add_argument("--allow-dirty", action="store_true", help="build although files are uncommitted (recorded)")
    args = ap.parse_args()

    name = f"BeyondVision_Review_Round{args.round}" + (f"_{args.tag}" if args.tag else "")
    out = ROOT / f"{name}.zip"
    dirty = git("status", "--porcelain").strip()
    if dirty and not args.allow_dirty:
        sys.exit(f"working tree is not clean; commit first:\n{dirty}")
    commit = git("rev-parse", "HEAD").strip()
    subject = git("log", "-1", "--format=%s").strip()
    committed = git("log", "-1", "--format=%cI").strip()
    history = git("log", "--format=%h %cI %s").strip().splitlines()

    files = [f for f in git("ls-files", "-z").split("\0") if f and f not in LABEL_BEARING]
    left_out = [f for f in LABEL_BEARING if (ROOT / f).exists()]
    blobs, problems, flagged = {}, [], []
    for f in sorted(files):
        data = (ROOT / f).read_bytes()
        if f.startswith(FORBIDDEN_PREFIX) or f.endswith(FORBIDDEN_SUFFIX) or Path(f).name.startswith(".env"):
            problems.append(f"forbidden path: {f}")
        if len(data) > MAX_BYTES:
            problems.append(f"larger than {MAX_BYTES} bytes: {f}")
        hits = sorted({m.group(0)[:60].decode("utf-8", "replace") for m in SECRET.finditer(data)})
        if hits:
            flagged.append((f, hits))
        blobs[f] = data
    for f, hits in flagged:                               # credentials stop the build; e-mail addresses are reported
        if any("PRIVATE KEY" in h or h.lower().startswith(("api", "sk-")) for h in hits):
            problems.append(f"credential-like text in {f}")
    if problems:
        sys.exit("refusing to build:\n  " + "\n  ".join(problems))

    freeze_state = {FREEZE_FILES[0]: freeze_status(FREEZE_FILES[0], "final"), FREEZE_FILES[1]: freeze_status(FREEZE_FILES[1], "gpt01")}
    access_log = ROOT / "reports/label_access_log.jsonl"
    reads = [json.loads(line) for line in access_log.read_text().splitlines()] if access_log.exists() else []
    partitions = {}
    for f in files:
        if f.startswith("reports/") and f.endswith(".json"):
            body = json.loads(blobs[f])
            partitions[f] = body.get("partition", f"dev_steps = {body.get('dev_steps')}")

    test_cmd = [sys.executable, "-m", "pytest", "-q"]
    test = subprocess.run(test_cmd, cwd=ROOT, capture_output=True, text=True)
    test_tail = "\n".join(test.stdout.strip().splitlines()[-4:])

    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = "not installed"
    now = datetime.now(ZoneInfo("Europe/Stockholm"))
    config = (ROOT / "configs/dev_experiments.json").read_text().strip()
    notes = (ROOT / f"docs/reviews/round{args.round}/PACKAGE_NOTES.md").read_text().strip()
    questions = review_questions(args.round)
    manifest_copy = MANIFEST if not args.tag else MANIFEST.replace(".md", f"_{args.tag}.md")

    lines = [
        f"# Review package manifest — round {args.round}" + (f" ({args.tag})" if args.tag else ""),
        "",
        "Team Beyond Vision, challenge 1.3 \"Decision-Making Forensics\". Generated by "
        "`scripts/make_review_package.py`; the sections from \"Reproducing the experiments\" onwards come from "
        f"`docs/reviews/round{args.round}/PACKAGE_NOTES.md`.",
        "",
        "## Build",
        "",
        "| | |",
        "|---|---|",
        f"| Archive | `{out.name}` |",
        f"| Git commit | `{commit}` |",
        f"| Commit subject | {subject} |",
        f"| Commit time | {committed} |",
        f"| Package created | {now.strftime('%Y-%m-%d %H:%M:%S %Z (UTC%z)')} |",
        f"| Uncommitted changes at build time | {'**yes** — ' + dirty.replace(chr(10), '; ') if dirty else 'none (working tree clean)'} |",
        f"| Files | {len(files)} tracked files + this manifest |",
        "",
        "Every packaged file is byte-identical to the file in that commit. The manifest itself is generated and "
        f"is committed afterwards as `docs/reviews/round{args.round}/{manifest_copy}`.",
        "",
        "Commit history:",
        "",
        "```",
        *history,
        "```",
        "",
        "## Environment",
        "",
        f"- Python {platform.python_version()} ({platform.python_implementation()}), {platform.system()} "
        f"{platform.release()}, {platform.machine()}",
        "- Installed versions actually used for the results and the test run below:",
        "",
        "| Package | Version |",
        "|---|---|",
        *[f"| {p} | {v} |" for p, v in versions.items()],
        "",
        "`requirements.txt` gives lower bounds only; the table above is the working set.",
        "",
        "## Tests",
        "",
        f"Command: `.venv/bin/python -m pytest -q` (run by the build script as `{Path(sys.executable).name} -m pytest -q`).",
        f"Exit code: {test.returncode}.",
        "",
        "```",
        test_tail,
        "```",
        "",
        "## Protected-label checks made by the build script",
        "",
        "| Check | Result |",
        "|---|---|",
        *[f"| `{f}` | {state} |" for f, state in freeze_state.items()],
        f"| Protected-label reads logged in `reports/label_access_log.jsonl` | {len(reads)} |",
        f"| … of which on LOCKED steps (last step >= 70) | {sum(r['last_step'] >= 70 for r in reads)} |",
        "| Tracked files under `data/`, or with a data/archive/key extension | none |",
        "| Credential-like strings in tracked files | none |",
        *[f"| `{f}` declares partition | {p} |" for f, p in sorted(partitions.items())],
        "",
        "`dmf.dataset.load_choices` refuses LOCKED steps unless `configs/final_eval_frozen.json` is a valid sealed record, "
        "and `gpt2` labels unless `reports/frozen/gpt01_content_models.json` is one (`tests/test_protocol.py`, mock data).",
        "",
    ]
    if reads:
        lines += ["Logged protected reads:", "", "| Time | Commit | Trace | Steps | Purpose |", "|---|---|---|---|---|",
                  *[f"| {r['time']} | `{(r['git_commit'] or '')[:7]}` | {r['trace']} | {r['first_step']}–{r['last_step']} | {r['purpose']} |"
                    for r in reads], ""]
    if flagged:
        lines += ["E-mail-like strings found in tracked files (reported, not removed):", ""]
        lines += [f"- `{f}`: {', '.join(h)}" for f, h in flagged]
        lines += [""]
    lines += [
        "## Experiment configuration (`configs/dev_experiments.json`, verbatim)",
        "",
        "```json",
        config,
        "```",
        "",
        notes,
        "",
        f"## Questions for independent review (from `docs/REVIEW_LOG.md`, round {args.round})",
        "",
        *[f"{i}. {q}" for i, q in enumerate(questions, 1)],
        "",
        "## File list",
        "",
        "| Path | Bytes | SHA-256 |",
        "|---|---|---|",
        *[f"| `{f}` | {len(blobs[f]):,} | `{sha256(blobs[f])}` |" for f in sorted(blobs)],
        "",
        "Not included: `data/` (raw organiser files), `data.zip`, `.venv/`, `.git/`, caches, and anything else "
        "matched by `.gitignore`." + ("" if not left_out else " Also left out on purpose, although tracked in git, because it "
        "contains the LOCKED labels step by step: " + ", ".join(f"`{f}` (SHA-256 `{sha256((ROOT / f).read_bytes())}`, the value "
        "recorded in `reports/locked_eval.json`)" for f in left_out) + ". Figures and tables built from it are included."),
        "",
    ]
    manifest = "\n".join(lines).encode()

    members = {**blobs, MANIFEST: manifest}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(members):
            z.writestr(zipfile.ZipInfo(f, date_time=now.timetuple()[:6]), members[f], zipfile.ZIP_DEFLATED)

    with zipfile.ZipFile(out) as z:                       # verify the archive as written
        assert z.testzip() is None, "CRC error in archive"
        assert sorted(z.namelist()) == sorted(members), "member list differs"
        for f, data in members.items():
            assert sha256(z.read(f)) == sha256(data), f"content differs: {f}"
    copy = ROOT / f"docs/reviews/round{args.round}/{manifest_copy}"
    copy.write_bytes(manifest)

    print(f"tests: exit {test.returncode} — {test_tail.splitlines()[-1] if test_tail else 'no output'}")
    print(f"commit {commit[:7]}  files {len(members)}  size {out.stat().st_size:,} bytes")
    print(f"archive verified: CRC ok, {len(members)} members, contents match")
    print(f"sha256 {sha256(out.read_bytes())}")
    print(f"wrote {out}")
    print(f"wrote {copy}")
    if test.returncode != 0:
        sys.exit("tests failed; the package was written, and the failure is recorded in the manifest")


if __name__ == "__main__":
    main()
