"""Integrity check for the submission package (standard library only, read-only).

Usage, from the package root (the directory that contains this file):

    python -I -B verify_package.py                 # core package
    python -I -B verify_package.py --supplement    # also check the replication supplement,
                                                   # after it has been extracted into this directory

Checks performed
1. Every file listed in PACKAGE_MANIFEST.json exists and has the recorded SHA-256.
2. FREEZE_MANIFEST.json matches FREEZE_MANIFEST.sha256 (the accepted freeze v4).
3. Every file listed in freeze v4 is present and byte-identical, except the two internal
   working notes that were deliberately left out of the package (listed below).
4. With --supplement: every file in SUPPLEMENT_MANIFEST.json is present and matches.
Files that are not in a manifest (for example outputs/notebook_figures/ after running Path A,
or reproduction/<new run>/ after running Path B) are reported, not treated as failures.

Exit code 0 means PASS.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_FREEZE_V4 = "bc48798089c99f53e80d76dc8cfe73ebaa6a6d489e058f02bfc7997b2cf7e651"
INTENTIONALLY_EXCLUDED = {"CLAUDE_HANDOFF.md", "REVIEW_BRIEF.md"}  # internal working notes


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(listing: dict, label: str) -> list:
    bad = []
    for rel, digest in listing.items():
        p = ROOT / rel
        if not p.is_file():
            bad.append(f"{label}: missing {rel}")
        elif sha256(p) != digest:
            bad.append(f"{label}: hash mismatch {rel}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--supplement", action="store_true",
                    help="also verify the extracted replication supplement")
    a = ap.parse_args()
    problems = []

    pkg = json.loads((ROOT / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
    pkg_files = {k: v["sha256"] for k, v in pkg["files"].items()}
    problems += check(pkg_files, "package")

    fm_bytes = (ROOT / "FREEZE_MANIFEST.json").read_bytes()
    fm_digest = hashlib.sha256(fm_bytes).hexdigest()
    recorded = (ROOT / "FREEZE_MANIFEST.sha256").read_text(encoding="utf-8").split()[0]
    if not (fm_digest == recorded == EXPECTED_FREEZE_V4):
        problems.append(f"freeze: FREEZE_MANIFEST.json sha256 {fm_digest} != v4 {EXPECTED_FREEZE_V4}")
    freeze = json.loads(fm_bytes.decode("utf-8"))["files"]
    freeze_in_pkg = {k: v for k, v in freeze.items() if k not in INTENTIONALLY_EXCLUDED}
    problems += check(freeze_in_pkg, "freeze-v4")

    known = set(pkg_files) | {"PACKAGE_MANIFEST.json"}
    supp_files = {}
    if a.supplement:
        sm = ROOT / "SUPPLEMENT_MANIFEST.json"
        if not sm.is_file():
            problems.append("supplement: SUPPLEMENT_MANIFEST.json not found; extract the supplement into this directory first")
        else:
            supp_files = {k: v["sha256"] for k, v in json.loads(sm.read_text(encoding="utf-8"))["files"].items()}
            problems += check(supp_files, "supplement")
            known |= set(supp_files) | {"SUPPLEMENT_MANIFEST.json", "SUPPLEMENT_README.md"}

    extra = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
                   if p.is_file() and p.relative_to(ROOT).as_posix() not in known
                   and "__pycache__" not in p.parts)

    print(json.dumps({
        "package_files_checked": len(pkg_files),
        "freeze_v4_files_checked": len(freeze_in_pkg),
        "freeze_v4_files_intentionally_excluded": sorted(INTENTIONALLY_EXCLUDED),
        "supplement_files_checked": len(supp_files),
        "files_not_in_any_manifest": len(extra),
        "files_not_in_any_manifest_first_20": extra[:20],
        "problems": problems,
        "status": "PASS" if not problems else "FAIL",
    }, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
