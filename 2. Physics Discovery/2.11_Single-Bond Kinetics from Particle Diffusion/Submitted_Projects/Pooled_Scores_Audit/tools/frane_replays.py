"""Run Frane's packaged replays after checking every file against tools/frane_replays.json.

Each pack lives in tasks/<ID>/reproduction/ and its entry point is run as
`python -IB replay.py` with no arguments from an empty temporary directory.
A pack passes only when every listed file is present with the recorded SHA-256,
no unlisted file is present, and the entry point exits with status 0.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "tools/frane_replays.json").read_text())
IGNORED = {"__pycache__", ".DS_Store"}
TIMEOUT = 600


class PackError(Exception):
    pass


def _safe(name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts or "\\" in name:
        raise PackError(f"unsafe file name {name!r}")
    return rel


def verify(task, root=ROOT, manifest=None):
    """Check the pack's files against the manifest and return the pack folder."""
    meta = (manifest or MANIFEST)[task]
    folder = root / "tasks" / task / "reproduction"
    files = meta["files"]
    if meta["entry"] not in files:
        raise PackError("entry point is not anchored in the manifest")
    if not folder.is_dir():
        raise PackError(f"missing pack {folder.relative_to(root)}")
    for name, digest in files.items():
        path = folder.joinpath(*_safe(name).parts)
        if path.is_symlink() or not path.is_file():
            raise PackError(f"missing file {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise PackError(f"digest mismatch for {name}")
    present = {p.relative_to(folder).as_posix() for p in folder.rglob("*")
               if (p.is_file() or p.is_symlink()) and not IGNORED & set(p.relative_to(folder).parts)
               and p.suffix != ".pyc"}
    extra = sorted(present - files.keys())
    if extra:
        raise PackError("unlisted files " + ", ".join(extra))
    return folder


def replay(task, root=ROOT, manifest=None):
    """Verify the pack, run its entry point and return its standard output."""
    folder = verify(task, root, manifest)
    entry = folder / (manifest or MANIFEST)[task]["entry"]
    with tempfile.TemporaryDirectory() as cwd:
        try:
            result = subprocess.run([sys.executable, "-IB", str(entry)], cwd=cwd, capture_output=True,
                                    text=True, timeout=TIMEOUT, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise PackError(f"timed out after {TIMEOUT} s") from None
    if result.returncode != 0:
        tail = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["no output"]
        raise PackError(f"exit status {result.returncode}: {tail[0]}")
    verify(task, root, manifest)  # the run must not have changed the anchored files
    return result.stdout
