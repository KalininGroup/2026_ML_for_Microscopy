import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_v0_files_match_freeze_manifest():
    manifest = json.loads((ROOT / "configs/label_free/v0_freeze.json").read_text())
    changed = [f for f, h in manifest["files"].items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    assert not changed, f"frozen v0 files changed: {changed}"
