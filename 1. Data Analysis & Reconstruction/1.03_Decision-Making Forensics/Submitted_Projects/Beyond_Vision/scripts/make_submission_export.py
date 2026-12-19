"""Build a separate, audited copy of the project for submission — without the research Git history.

    python scripts/make_submission_export.py --profile restricted [--git]
    python scripts/make_submission_export.py --profile public     [--git]

Why a separate copy: reports/locked_eval_per_step.json (the held-out choices, step by step) is part of
the local research history, so that history must not be pushed anywhere it is not meant to be read.
This script never touches that history. It copies an allowlisted set of committed files into
release/BeyondVision_Submission_<profile>/ (git-ignored), rebuilds the aggregate report there as a
test of the distributed version, audits the result and writes SUBMISSION_MANIFEST.md and a ZIP.
With --git it also initialises a fresh repository with a single commit inside the copy.

Profiles (which one is used, and where it goes, is the lead's decision):
  restricted  for an access-controlled repository or folder read by the judges. Everything tracked
              except the files in NEVER.
  public      additionally leaves out the organisers' own files, every figure, slide and notebook that
              shows the organisers' AFM image or patches, and every figure that shows held-out choices.
Neither profile contains raw data or the per-step file. Nothing is pushed or published by this script.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release"
MANIFEST = "SUBMISSION_MANIFEST.md"

# Never exported, whatever the profile.
NEVER = {"reports/locked_eval_per_step.json": "held-out (LOCKED) choices, step by step"}
FORBIDDEN_PREFIX = ("data/", ".venv/", "venv/", ".git/", "release/")
FORBIDDEN_SUFFIX = (".pkl", ".pickle", ".ibw", ".zip", ".npy", ".npz", ".pem", ".key", ".pyc")

# Every tracked image and notebook must appear here, so that a new figure cannot slip into an export unclassified.
ORGANISER, IMAGERY, HELD_OUT, AGGREGATE = "organiser file", "shows the organisers' AFM image or patches", \
    "shows held-out choices on the organisers' image or patches", "aggregate"
CLASS = {
    "1.3_README.md": ORGANISER, "Introduction.md": ORGANISER, "llm_decision_making.ipynb": ORGANISER,
    "notebooks/final_report.ipynb": HELD_OUT,                       # embeds the two figures below
    "notebooks/final_report_aggregate.ipynb": AGGREGATE,
    "reports/figures/final_preference_maps.png": HELD_OUT,
    "reports/figures/final_chosen_vs_predicted.png": HELD_OUT,
    "reports/video/06_maps.png": HELD_OUT,
    "reports/video/assets/06_map_panels.png": HELD_OUT,              # the map panels that 06_maps.png is composed from
    "reports/video/01_title.png": IMAGERY,                           # image, one DEV candidate set, two DEV choices
    "reports/video/05_rewards.png": IMAGERY,                         # nine windows of the image (label-free model output)
    "reports/figures/utility_maps_dev.png": IMAGERY,                 # image with DEV choices
    "reports/figures/feature_probe.png": IMAGERY,                    # real example patches next to synthetic ones
    "reports/figures/final_accuracy_locked.png": AGGREGATE,
    "reports/figures/final_contrasts_locked.png": AGGREGATE,
    "reports/figures/final_reward_functions.png": AGGREGATE,
    "reports/figures/final_transfer_locked.png": AGGREGATE,
    "reports/figures/coefficients_gpt01_dev.png": AGGREGATE,
    "reports/figures/explanation_models_dev.png": AGGREGATE,
    "reports/figures/gpt2_transfer_dev.png": AGGREGATE,
    "reports/figures/leading_feature_dev.png": AGGREGATE,
    "reports/figures/pooling_by_representation_dev.png": AGGREGATE,
    "reports/figures/recovery_benchmark.png": AGGREGATE,
    "reports/video/02_model.png": AGGREGATE, "reports/video/03_protocol.png": AGGREGATE,
    "reports/video/04_accuracy.png": AGGREGATE,
    "reports/video/07_contrasts.png": AGGREGATE, "reports/video/08_transfer.png": AGGREGATE,
    "reports/video/09_limits.png": AGGREGATE,
    # alternates of slides 1, 5 and 6 for a public video: schematic or counts only
    "reports/video/01_title_public.png": AGGREGATE, "reports/video/05_rewards_public.png": AGGREGATE,
    "reports/video/06_maps_public.png": AGGREGATE,
    "docs/abstract/fig1_heldout_accuracy.png": AGGREGATE,
}
MUST_CLASSIFY = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".ipynb", ".pdf", ".mp4", ".mov")
DROPPED_BY = {"restricted": (), "public": (ORGANISER, IMAGERY, HELD_OUT)}
# Rebuilt inside the copy (the aggregate route a reader can run), and compared with the committed versions.
REBUILT_IDENTICAL = ("reports/final_results.md", "reports/figures/final_contrasts_locked.png",
                     "reports/figures/final_reward_functions.png", "reports/figures/final_transfer_locked.png")
REBUILT_IN_PLACE = ("notebooks/final_report_aggregate.ipynb",)      # its outputs describe the copy it was built in

SECRET = re.compile(rb"BEGIN [A-Z ]*PRIVATE KEY|api[_-]?key\s*[=:]\s*['\"][^'\"]{12,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}"
                    rb"|AKIA[0-9A-Z]{16}")
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
LOCAL_PATH = re.compile(rb"/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|[A-Z]:\\\\Users\\\\")
PER_STEP_KEYS = (b'"place_of_selected"', b'"rank_of_selected"', b'"logp_of_selected"')


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def classify(tracked: list[str], profile: str) -> tuple[list[str], dict[str, str]]:
    """Split tracked files into those exported under ``profile`` and those left out, with the reason."""
    unclassified = [f for f in tracked if f.endswith(MUST_CLASSIFY) and f not in CLASS and not f.startswith("docs/abstract/")]
    if unclassified:
        raise SystemExit(f"classify these files in CLASS before exporting: {unclassified}")
    keep, dropped = [], {}
    for f in tracked:
        if f in NEVER:
            dropped[f] = f"never exported: {NEVER[f]}"
        elif f.startswith(FORBIDDEN_PREFIX) or f.endswith(FORBIDDEN_SUFFIX):
            dropped[f] = "never exported: forbidden location or file type"
        elif CLASS.get(f) in DROPPED_BY[profile]:
            dropped[f] = f"not in the {profile} profile: {CLASS[f]}"
        else:
            keep.append(f)
    return keep, dropped


def public_readme(text: str, dropped: dict[str, str]) -> tuple[str, int]:
    """Replace embedded figures that are not in the copy by a one-line note, so the README has no broken images."""
    count = 0

    def swap(match):
        nonlocal count
        if match.group(2) in dropped:
            count += 1
            return f"*(Figure `{match.group(2)}` — {match.group(1).lower()} — is not included in this copy: it {CLASS[match.group(2)]}.)*"
        return match.group(0)

    return re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", swap, text), count


def label_like_arrays(node, path=""):
    """Integer lists of length 30, 70 or 100 with every value in 0..19: what a column of choices would look like."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield from label_like_arrays(v, f"{path}/{k}")
    elif isinstance(node, list):
        if len(node) in (30, 70, 100) and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 20 for v in node):
            yield path
        else:
            for i, v in enumerate(node):
                if isinstance(v, (dict, list)):
                    yield from label_like_arrays(v, f"{path}[{i}]")


def audit(out: Path, per_step_sha: str) -> dict:
    """Checks on the finished copy. Returns findings; ``blocking`` must be empty for the export to stand."""
    blocking, emails, paths, arrays, notebooks, total = [], {}, {}, [], {}, 0
    for p in sorted(q for q in out.rglob("*") if q.is_file() and ".git" not in q.relative_to(out).parts):
        rel, data = p.relative_to(out).as_posix(), p.read_bytes()
        total += len(data)
        if rel.startswith(FORBIDDEN_PREFIX) or rel.endswith(FORBIDDEN_SUFFIX) or rel in NEVER:
            blocking.append(f"forbidden file: {rel}")
        if sha256(data) == per_step_sha or (rel.endswith(".json") and any(k in data for k in PER_STEP_KEYS)):
            blocking.append(f"per-step content: {rel}")
        if SECRET.search(data):
            blocking.append(f"secret-like string: {rel}")
        if p.suffix in (".md", ".py", ".json", ".jsonl", ".txt", ".toml", ".log", ".ipynb", ".html", ""):
            found = sorted({m.decode() for m in EMAIL.findall(data)})
            if found:
                emails[rel] = found
            found = sorted({m.decode() for m in LOCAL_PATH.findall(data)})
            if found:
                paths[rel] = found
        if p.suffix == ".json":
            arrays += [f"{rel}:{a}" for a in label_like_arrays(json.loads(data))]
        if p.suffix == ".ipynb":
            cells = json.loads(data)["cells"]
            notebooks[rel] = sum("image/png" in o.get("data", {}) for c in cells for o in c.get("outputs", []))
    blocking += [f"array that looks like a column of choices: {a}" for a in arrays]
    blocking += [f"local path in {rel}: {found}" for rel, found in paths.items()]
    return {"blocking": blocking, "emails": emails, "notebook_images": notebooks, "bytes": total}


def run_in_copy(out: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(out / "src"), "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg"}
    return subprocess.run([sys.executable, *args], cwd=out, env=env, capture_output=True, text=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=sorted(DROPPED_BY), default="restricted")
    parser.add_argument("--git", action="store_true", help="initialise a fresh repository with one commit inside the copy")
    args = parser.parse_args()

    if git("status", "--porcelain").strip():
        raise SystemExit("working tree is not clean: commit first, the export is built from committed files")
    commit = git("rev-parse", "HEAD").strip()
    tracked = git("ls-files").splitlines()
    keep, dropped = classify(tracked, args.profile)
    result = json.loads((ROOT / "reports/locked_eval.json").read_text())
    per_step_sha = result["per_step_file"]["sha256"]

    out = RELEASE / f"BeyondVision_Submission_{args.profile}"
    if out.exists():
        shutil.rmtree(out)                                           # a previous export of the same profile; nothing else lives here
    for f in keep:
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, out / f)
    changed = {}
    for f in keep:                                                   # absolute paths of this machine, e.g. "wrote <root>/reports/x.json" in run logs
        if f.endswith((".log", ".txt", ".md", ".json", ".jsonl")) and str(ROOT).encode() in (out / f).read_bytes():
            (out / f).write_bytes((out / f).read_bytes().replace(str(ROOT).encode() + b"/", b"").replace(str(ROOT).encode(), b"."))
            changed[f] = "the absolute path of the project folder on the research machine replaced by a relative path"
    if args.profile == "public":
        text, n = public_readme((out / "README.md").read_text(), dropped)
        (out / "README.md").write_text(text)
        changed["README.md"] = f"{n} embedded figure(s) that are not in this copy replaced by a one-line note"
        for f in keep:                                               # other people's addresses quoted from the organisers' files
            if f.endswith((".md", ".txt", ".json", ".jsonl", ".log")) and EMAIL.search((out / f).read_bytes()):
                (out / f).write_bytes(EMAIL.sub(b"(e-mail address removed)", (out / f).read_bytes()))
                changed[f] = (changed[f] + "; " if f in changed else "") + "an e-mail address quoted from the organisers' files removed"

    # ---- the distributed version must work on its own: no data/, no per-step file
    assert not (out / "data").exists() and not (out / "reports/locked_eval_per_step.json").exists()
    steps = {}
    for label, cmd in (("aggregate report", ["scripts/make_final_report.py", "--aggregate"]),
                       ("aggregate notebook", ["scripts/build_notebook.py", "--aggregate"]),
                       ("tests", ["-m", "pytest", "-q", "-p", "no:cacheprovider"])):
        run = run_in_copy(out, *cmd)
        steps[label] = (run.stdout.strip().splitlines() or [""])[-1] if run.returncode == 0 else None
        if run.returncode:
            raise SystemExit(f"{label} failed in the copy:\n{run.stdout}\n{run.stderr}")
    using = run_in_copy(out, "-c", "import dmf, pathlib; print(pathlib.Path(dmf.__file__).resolve())").stdout.strip()
    assert using.startswith(str(out.resolve())), f"the copy's own package was not the one tested: {using}"
    for f in REBUILT_IDENTICAL:
        if (out / f).read_bytes() != (ROOT / f).read_bytes():
            raise SystemExit(f"{f} rebuilt in the copy differs from the committed file")
    for f in REBUILT_IN_PLACE:
        changed[f] = "rebuilt and executed inside this copy (its integrity output describes this copy: no raw data, no per-step file)"
    for junk in list(out.rglob("__pycache__")) + list(out.rglob(".pytest_cache")):
        shutil.rmtree(junk)

    findings = audit(out, per_step_sha)
    if findings["blocking"]:
        raise SystemExit("export refused:\n  " + "\n  ".join(findings["blocking"]))

    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != MANIFEST)
    now = datetime.now(ZoneInfo("Europe/Stockholm")).isoformat(timespec="seconds")
    result_commit = git("log", "-1", "--format=%H", "--", "reports/locked_eval.json").strip()
    record_commit = git("log", "-1", "--format=%H", "--", "configs/final_eval_frozen.json").strip()
    lines = [
        "# Submission copy — manifest", "",
        f"- **Profile:** `{args.profile}` — " + ("for an access-controlled location read by the judges" if args.profile == "restricted"
                                               else "without organiser files, AFM imagery or figures showing held-out choices"),
        f"- **Built:** {now} by `scripts/make_submission_export.py` from research commit `{commit}`",
        f"- **Files:** {len(files)} (+ this manifest), {findings['bytes'] / 1e6:.1f} MB",
        "- **Not a copy of the research repository's history.** The research history stays local as the audit record. "
        "The commit ids below are provenance; they are not commits of this copy.", "",
        "## Provenance (research repository, local)", "",
        "| What | Commit |", "|---|---|",
        f"| Source code state from which the final freeze record was built | `{result['freeze_commit']}` |",
        f"| Commit that contains the sealed final freeze record; the evaluation ran at this commit | `{result['run']['git_commit']}` ({record_commit[:7]} is the last commit touching the record) |",
        f"| Commit that contains the result of the single held-out evaluation | `{result_commit}` |",
        f"| Commit this copy was built from | `{commit}` |", "",
        f"Final freeze record seal `{result['final_freeze_record_sha256']}`; reviewed preview seal `{result['reviewed_preview_sha256']}`; "
        f"evaluation run {result['run']['time']}.", "",
        "## What is not in this copy", "",
        "| File or input | Reason |", "|---|---|",
        "| `data/` (eleven organiser files) | raw data, distributed by the organisers; never tracked |",
        *[f"| `{f}` | {why} |" for f, why in sorted(dropped.items())], "",
        f"The per-step file's SHA-256 is recorded in `reports/locked_eval.json` (`{per_step_sha[:16]}…`), so a holder of the file can "
        "show that it is the one written by the evaluation.", "",
        "## Files that differ from the research commit", "",
        *([f"- `{f}`: {why}" for f, why in sorted(changed.items())] or ["- none"]), "",
        "## Checks run on this copy (no raw data, no per-step file present)", "",
        f"- `scripts/make_final_report.py --aggregate`: passed; `{'`, `'.join(REBUILT_IDENTICAL)}` rebuilt byte-identical to the committed files",
        f"- `scripts/build_notebook.py --aggregate`: {steps['aggregate notebook']}",
        f"- `python -m pytest -q`: {steps['tests']} (tests that read the organisers' data are skipped here; all run in the research repository)",
        "- No file with a forbidden location or type; no per-step content; no secret-like string; no local user path; "
        "no JSON array that looks like a column of choices (30, 70 or 100 integers in 0–19).",
        "- Images embedded in notebook outputs: " + "; ".join(f"`{n}` {k}" for n, k in sorted(findings["notebook_images"].items())) + ".",
        "- E-mail-like strings (listed, not blocking): " + ("; ".join(f"`{f}`: {', '.join(v)}" for f, v in sorted(findings["emails"].items())) or "none") + ".", "",
        "## Data-sharing notes for whoever publishes this copy", "",
        "- A copy without labels is not automatically a copy without data. Files in this copy that show the organisers' AFM image, "
        "patches or choices: " + (", ".join(f"`{f}`" for f in sorted(CLASS) if CLASS[f] in (IMAGERY, HELD_OUT) and f in keep) or "none") + ".",
        "- Result files contain model coefficients, aggregate statistics, and (in the freeze records) model predictions for the "
        "held-out candidate sets; they contain no selection.",
        "- The organisers' licence and data-sharing terms were not established by this project; check them before making any copy public.",
        "- If a fresh Git repository is created from this copy, its commit carries the committer's name and e-mail address.", "",
        "## Files", "", "| File | Bytes | SHA-256 |", "|---|---|---|",
        *[f"| `{f}` | {(out / f).stat().st_size} | `{sha256((out / f).read_bytes())}` |" for f in files], "",
    ]
    (out / MANIFEST).write_text("\n".join(lines))

    archive = RELEASE / f"{out.name}.zip"
    archive.unlink(missing_ok=True)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files + [MANIFEST]:
            z.write(out / f, f"{out.name}/{f}")
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(files) + 1
    if args.git:
        git("init", "-q", "-b", "main", cwd=out)
        git("add", "-A", cwd=out)
        git("commit", "-q", "-m", f"Decision-Making Forensics, team Beyond Vision: submission copy ({args.profile})\n\n"
            f"Audited export of research commit {commit[:12]}; see {MANIFEST}.", cwd=out)
        assert not git("status", "--porcelain", cwd=out).strip() and git("rev-list", "--count", "HEAD", cwd=out).strip() == "1"
    print(f"profile {args.profile}: {len(files) + 1} files, {findings['bytes'] / 1e6:.1f} MB, {len(dropped)} tracked file(s) left out")
    print(f"  copy    {out.relative_to(ROOT)}" + ("  (fresh git repository, 1 commit)" if args.git else ""))
    print(f"  archive {archive.relative_to(ROOT)}  sha256 {sha256(archive.read_bytes())}")
    print(f"  tests in the copy: {steps['tests']}")


if __name__ == "__main__":
    main()
