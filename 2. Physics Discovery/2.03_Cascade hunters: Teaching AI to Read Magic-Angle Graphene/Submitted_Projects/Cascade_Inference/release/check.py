"""Check tracked release inputs, local Markdown links and published aggregates."""
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

from evaluation.check import DIGESTS, REV, sha
from notes.phase2.figures import SPECS, validate
from notes.phase2.provenance import STARTER
from release.submissions import check_files

ROOT = Path.cwd()
ALLOWED = {".py", ".md", ".json", ".svg", ".pdf", ".png"}
SPECIAL = {".gitignore", ".python-version", "env.sh", "Makefile", "pyproject.toml",
           "uv.lock", "scripts/add-agent"}
PRIVATE = {"data", "artifacts", "scratch", "runs", "submission", ".local", ".cache", ".venv"}


def inventory():
    if not (ROOT / ".git").exists():
        raise RuntimeError("Use the root of a Git checkout")
    files = set(subprocess.check_output(["git", "ls-files", "-z"], text=True).split("\0")[:-1])
    for name in sorted(files):
        p = Path(name)
        if name == "submission/.gitkeep" and p.is_file() and not p.is_symlink() and not p.stat().st_size:
            continue
        if (name == "GOAL.md" or PRIVATE.intersection(p.parts)
                or p.name in {"private.json", "association.json", "credentials.json", "token.json"}
                or p.resolve() != p.absolute() or not p.is_file() or p.stat().st_size >= 2**20
                or (name not in SPECIAL and p.name != ".gitkeep" and p.suffix not in ALLOWED)
                or (p.suffix in {".svg", ".pdf", ".png"} and not name.startswith("figures/curated/"))):
            raise ValueError(f"Review unexpected tracked file {name}")
        if p.suffix == ".json":
            json.loads(p.read_text())
        if p.suffix == ".py":
            compile(p.read_bytes(), name, "exec")
    print(f"Checked {len(files)} tracked paths, Python syntax and JSON")
    return files


def check_docs(files):
    """Check inline Markdown links, images and plain heading anchors used here."""
    docs = {name: Path(name).read_text() for name in files if name.endswith(".md")}
    count = 0
    for name, content in docs.items():
        for link in re.findall(r'\]\(([^)\s]+)\)', content):
            url = urlsplit(link)
            if url.scheme in {"https", "http", "mailto"}:
                continue
            p = Path(name)
            if url.path:
                p = p.parent / unquote(url.path)
            target = p.resolve().relative_to(ROOT).as_posix()
            if target not in files and not any(f.startswith(target + "/") for f in files):
                raise ValueError(f"Missing target in {name}: {link}")
            if url.fragment:
                headings = re.findall(r"^#{1,6} (.+)$", docs[target], re.M)
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                if unquote(url.fragment) not in anchors:
                    raise ValueError(f"Missing anchor in {name}: {link}")
            count += 1
    print(f"Checked {count} local links across {len(docs)} Markdown files")


def table_rows(path, first_column):
    """Read a simple pipe table without depending on Markdown boldface."""
    lines = Path(path).read_text().replace("**", "").splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith(f"| {first_column} |"))
    for line in lines[header + 2:]:
        if not line.startswith("|"):
            break
        yield [cell.strip() for cell in line.strip("|").split("|")]


def check_tables(cohort):
    scores = table_rows("README.md", "Frozen method")
    for spec, row in zip(SPECS, scores, strict=True):
        label = "Official baseline" if spec == "baseline/official" else spec.replace("/", " ").capitalize()
        counts = cohort["groups"]["all/all"][spec]
        ticks = cohort["analysis"]["methods"][spec]["ticks"]
        expected = [label, str(ticks), f"{ticks / 480:.2%}", str(counts["near_n"]), str(counts["exact_n"])]
        if row != expected:
            raise ValueError(f"README disagrees with synthetic evidence for {spec}")

    # Phase 4 uses the same panel names in the handoff and public table.
    matches = table_rows("notes/phase4/handoff.md", "STM scan")
    panels = table_rows("README.md", "STM panel")
    for original, public in zip(matches, panels, strict=True):
        if public != original:
            raise ValueError(f"README disagrees with experimental handoff for {original[0]}")
    print("Matched both README tables to the scientific records")


def check_evidence():
    manifest = json.loads(Path("release/manifest.json").read_text())
    check_files(manifest["tracked_sha256"])
    assert manifest["starter"] == STARTER and manifest["dataset"] == REV
    assert manifest["theory_sha256"] == DIGESTS["theory"]
    freeze = json.loads(Path("evaluation/freezes/phase2.json").read_text())
    assert freeze["frozen"] and freeze["candidates"] == list(SPECS)
    check_files({f"configs/{spec}.json": h for spec, h in freeze["config_sha256"].items()})
    config = json.loads(Path("configs/a4/direct.json").read_text())
    assert manifest["seed"] == config["seed"]
    for name, digest in config["files"].items():
        assert manifest["private_sha256"]["artifacts/a4/" + name] == digest

    cohort = json.loads(Path("results/curated/phase2/holdout.json").read_text())
    validate(cohort)
    check_tables(cohort)
    assert cohort["record"]["revision"] == manifest["freeze"]
    assert cohort["analysis"]["recommendation"] == manifest["selection"]
    for name, values in cohort["groups"]["all/all"].items():
        ticks = cohort["analysis"]["methods"][name]["ticks"]
        assert values["weighted_near"] == ticks / 480
        print(f"{name:18} synthetic {ticks}/480 weighted, {values['near_n']} near, {values['exact_n']} exact")

    seal = Path("notes/phase4/freeze.json")
    evidence = json.loads(Path("results/curated/phase4/provenance.json").read_text())
    assert evidence["freeze_sha256"] == sha(seal)
    assert evidence["paired_sha256"] == json.loads(seal.read_text())["paired_sha256"]
    records = json.loads(Path("configs/phase4/review.json").read_text())["records"]
    for source, job in zip(records, evidence["runs"], strict=True):
        assert source["sha256"] == job["record_sha256"]
        assert all(source[k] == job[k] for k in ("id", "stage", "status"))
    print("Matched Phase 4 seal and aggregate provenance")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    check_docs(inventory())
    check_evidence()
