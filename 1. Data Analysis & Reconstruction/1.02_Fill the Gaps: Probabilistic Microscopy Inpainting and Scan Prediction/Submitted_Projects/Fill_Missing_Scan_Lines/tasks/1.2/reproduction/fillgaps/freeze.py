"""Fingerprint of everything that determines the method's output: package code, policy parameters,
model weights, calibration scales, organizer kit.  Written into hillclimb/HOLDOUT_UNLOCKED when the
method is frozen; every held-out run checks that the fingerprint has not changed since."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LATCH = ROOT / "hillclimb" / "HOLDOUT_UNLOCKED"
# figures.py only draws; __main__.py and hc.py only orchestrate, but hc.py holds the scoring harness, so it is included
CODE = sorted(p for p in (ROOT / "fillgaps").glob("*.py") if p.name not in ("figures.py", "__main__.py", "fast.py"))
FILES = CODE + [ROOT / "fillgaps" / "policy.json", ROOT / "fillgaps" / "policy_hedged.json", ROOT / "models" / "unet.pt",
                ROOT / "models" / "calibration.json", ROOT / "kit" / "starter_kit" / "scar.py", ROOT / "kit" / "starter_kit" / "evaluate.py",
                ROOT / "results" / "inventory" / "frames.csv"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fingerprint():
    return {str(p.relative_to(ROOT)): sha(p) for p in FILES}


_OK = False


def check():
    """Raise unless the method is frozen and unchanged since the freeze (hashed once per process)."""
    global _OK
    if _OK:
        return
    if not LATCH.exists():
        raise SystemExit("held-out acquisitions are reserved for the final replay (hillclimb/HOLDOUT_UNLOCKED is missing; run scripts/freeze.py)")
    frozen = json.loads(LATCH.read_text())["files"]
    now = fingerprint()
    changed = sorted(k for k in set(frozen) | set(now) if frozen.get(k) != now.get(k))
    if changed:
        raise SystemExit(f"method changed after the freeze: {changed}")
    _OK = True
