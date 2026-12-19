"""Extract the open-format packages from the challenge archive."""
from __future__ import annotations

import io
import os
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUTER = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "Hackathon 3 - Quantum Design Challenge.zip"
DEST = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(os.environ.get("FS122_DATA") or HERE / "data")
NAMES = {"Brass": "brass", "Polymer": "polymer", "Superconducting_Wire": "wire"}


def short_name(inner_zip: str) -> str:
    for k, v in NAMES.items():
        if k in inner_zip:
            return v
    raise ValueError(inner_zip)


def main():
    with zipfile.ZipFile(OUTER) as outer:
        for inner in [n for n in outer.namelist() if n.endswith(".zip")]:
            key = short_name(inner)
            with zipfile.ZipFile(io.BytesIO(outer.read(inner))) as z:
                n = 0
                for m in z.infolist():
                    if m.is_dir() or m.filename.endswith(".fsexp"):
                        continue
                    rel = Path(*Path(m.filename).parts[1:])  # drop the long top-level folder
                    out = (DEST / key / rel).resolve()
                    if not out.is_relative_to((DEST / key).resolve()):
                        raise ValueError(m.filename)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    if not out.exists() or out.stat().st_size != m.file_size:
                        out.write_bytes(z.read(m))
                    n += 1
            print(f"{inner} -> {DEST / key} ({n} files)")


if __name__ == "__main__":
    main()
