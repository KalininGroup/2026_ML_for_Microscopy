"""Assemble the static workstation site from its source and an export folder.

    python presentation/workstation/build.py EXPORT_DIR OUTPUT_DIR

EXPORT_DIR is the output of export_workstation.py (grid.json, model.json, frames/). The site
uses only relative URLs, so OUTPUT_DIR can be served at any subpath such as /last/.
"""

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = ("index.html", "style.css", "app.js", "engine.js")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path, help="New directory for the site")
    args = parser.parse_args()
    for name in ("grid.json", "model.json", "frames"):
        if not (args.export / name).exists():
            raise SystemExit(f"Missing {name} in {args.export}")
    args.output.mkdir(parents=True)
    for name in SOURCES:
        shutil.copyfile(HERE / name, args.output / name)
    shutil.copytree(args.export, args.output / "data")
    print(f"Built workstation site in {args.output}")


if __name__ == "__main__":
    main()
