"""Package recorded fixtures for the team. Fixtures are ~50-60 MB per seed: NOT in git.

    uv run python scripts/pack_fixtures.py                 # zip fixtures/ -> dist/fixtures.zip + rebuild fixtures/mini/
    uv run python scripts/pack_fixtures.py --upload        # also upload the zip to GitHub release `fixtures`
                                                           # (needs `gh auth login`; the repo is private)
fixtures/mini/ (layers binned 4x, no raw frames) IS committed: tests and CI use it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

from microscopy import config
from microscopy.instrument.fixtures import fixture_dirs, load_u16, save_u16

RELEASE_TAG = "fixtures"
MINI_BIN = 4


def make_mini(src: Path, dst: Path) -> None:
    """Small copy for git: layers binned MINI_BIN x, no frames, same meta/labels."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    meta = json.loads((src / "meta.json").read_text())
    for lay in meta["layers"]:
        img = load_u16(src / lay["file"]).astype(np.float64)
        h, w = img.shape[0] // MINI_BIN * MINI_BIN, img.shape[1] // MINI_BIN * MINI_BIN
        small = img[:h, :w].reshape(h // MINI_BIN, MINI_BIN, w // MINI_BIN, MINI_BIN).mean(axis=(1, 3))
        save_u16(dst / lay["file"], np.rint(small).astype(np.uint16))
        lay["pixel_m"] = float(lay["pixel_m"]) * MINI_BIN
    meta["mini"] = {"binned": MINI_BIN, "frames": "dropped"}
    (dst / "meta.json").write_text(json.dumps(meta, indent=1))
    if (src / "labels.json").exists():
        shutil.copy(src / "labels.json", dst / "labels.json")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--upload", action="store_true")
    p.add_argument("--mini-seeds", nargs="+", type=int, default=[1])
    a = p.parse_args(argv)
    dirs = fixture_dirs(config.FIXTURES_DIR)
    if not dirs:
        print("no fixtures under fixtures/: run scripts/record.py first")
        return 1
    dist = config.ROOT / "dist"
    dist.mkdir(exist_ok=True)
    zpath = dist / "fixtures.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:  # PNGs are already compressed
        for d in dirs:
            for f in d.rglob("*"):
                if f.is_file():
                    z.write(f, f.relative_to(config.FIXTURES_DIR))
    print(f"{zpath}: {zpath.stat().st_size / 1e6:.0f} MB, {len(dirs)} fixtures")
    for d in dirs:
        if int(d.name) in a.mini_seeds:
            make_mini(d, config.FIXTURES_DIR / "mini" / d.parent.name / d.name)
            print(f"mini: fixtures/mini/{d.parent.name}/{d.name}")
    if a.upload:
        have = subprocess.run(["gh", "release", "view", RELEASE_TAG], capture_output=True, check=False).returncode == 0
        if not have:
            subprocess.run(["gh", "release", "create", RELEASE_TAG, "--title", "Recorded sandbox fixtures",
                            "--notes", "Download with: uv run python scripts/fetch_fixtures.py"], check=True)
        subprocess.run(["gh", "release", "upload", RELEASE_TAG, str(zpath), "--clobber"], check=True)
        print(f"uploaded to release {RELEASE_TAG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
