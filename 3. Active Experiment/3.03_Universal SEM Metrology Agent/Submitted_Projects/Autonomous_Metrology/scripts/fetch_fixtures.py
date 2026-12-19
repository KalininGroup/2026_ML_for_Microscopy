"""Download the team's recorded fixtures (GitHub release `fixtures`) into fixtures/.

    uv run python scripts/fetch_fixtures.py

Needs the GitHub CLI logged in (`gh auth login`) with access to this private repo.
No GitHub access? Ask a teammate for dist/fixtures.zip and unzip it into fixtures/.
"""

from __future__ import annotations

import subprocess
import sys
import zipfile

from microscopy import config

RELEASE_TAG = "fixtures"


def main() -> int:
    dist = config.ROOT / "dist"
    dist.mkdir(exist_ok=True)
    r = subprocess.run(check=False, args=["gh", "release", "download", RELEASE_TAG, "--pattern", "fixtures.zip", "--dir", str(dist),
                        "--clobber"])
    if r.returncode != 0:
        print("download failed: run `gh auth login`, or get dist/fixtures.zip from a teammate")
        return 1
    with zipfile.ZipFile(dist / "fixtures.zip") as z:
        z.extractall(config.FIXTURES_DIR)
    n = len(list(config.FIXTURES_DIR.glob("*/*/meta.json")))
    print(f"fixtures/: {n} recorded sessions ready (FakeInstrument.from_fixture, harness --source fixtures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
