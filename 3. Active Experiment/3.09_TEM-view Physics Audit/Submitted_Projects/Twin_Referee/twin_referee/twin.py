"""Connects to TEM-view: the pinned version as it is, the repaired copy, or a repaired copy with one planted fault.

TEM-view itself is not in this repository (its licence does not allow that). Set TEMVIEW_ROOT to a checkout at the pinned
commit and TEMVIEW_KIT to the hackathon kit; scripts/get_twin.sh fetches both.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get("TWIN_REFEREE_BUILD", Path(tempfile.gettempdir()) / "twin-referee-build"))


def _paths():
    root = Path(os.environ.get("TEMVIEW_ROOT", HERE / "external" / "TEM-view")).resolve()
    kit = Path(os.environ.get("TEMVIEW_KIT", HERE / "external" / "TEM-view-hackathon-2026")).resolve()
    if not (root / "js" / "sim.js").exists() or not (kit / "kit" / "temview_kit").exists():
        raise SystemExit("TEM-view or the hackathon kit is missing: run scripts/get_twin.sh, or set TEMVIEW_ROOT and TEMVIEW_KIT")
    return root, kit


def _git_apply(folder, patch):
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(Path(folder).parent))
    r = subprocess.run(["git", "apply", str(patch)], cwd=folder, env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"could not apply {Path(patch).name}: {r.stderr}")


def build(name, fixes=True, edits=()):
    """A private copy of the files the headless simulator needs, with the fixes and then the edits [(file, old, new)]."""
    root, kit = _paths()
    out = BUILD / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copytree(root / "js", out / "js")
    shutil.copytree(root / "tools" / "temview-py", out / "tools" / "temview-py")
    shutil.copy(root / "package.json", out / "package.json")
    if "damage_follows_simulated_time" not in (out / "tools" / "temview-py" / "tests" / "test_headless.py").read_text():
        for p in sorted((kit / "kit" / "temview_kit" / "patches").glob("*.patch")):   # the organisers' own patch
            _git_apply(out, p)
    for p in sorted((HERE / "fixes").glob("*.patch")):
        if fixes is True or (fixes and p.name[:2] in fixes):       # True: all; a list such as ["02"]: only those
            _git_apply(out, p)
    for f, old, new in edits:
        s = (out / f).read_text()
        if s.count(old) != 1:
            raise RuntimeError(f"{name}: expected one match in {f}, found {s.count(old)}: {old[:60]!r}")
        (out / f).write_text(s.replace(old, new))
    return out


def connect(twin="original"):
    """twin: 'original', 'repaired', or the id of a planted fault (see faults.py)."""
    root, kit = _paths()
    if twin == "original":
        where = build("original", fixes=False)
    elif twin == "repaired":
        where = build("repaired")
    else:
        from .faults import FAULTS
        where = build(twin, edits=FAULTS[twin].edits)
    return connect_folder(where)


def connect_folder(folder):
    _, kit = _paths()
    sys.path.insert(0, str(kit / "kit"))
    import temview_kit as tk
    tk.PATCHES = []          # build() has already applied the organisers' patch; a planted fault beside it would confuse the kit
    before = os.environ.get("TEMVIEW_ROOT")
    os.environ["TEMVIEW_ROOT"] = str(folder)
    try:
        tem = tk.connect()
    finally:
        os.environ.pop("TEMVIEW_ROOT") if before is None else os.environ.update(TEMVIEW_ROOT=before)
    tem._start_profile = tem.profile()
    return tem
