"""Assemble the static twin site (HTML, CSS, JS and verified replay data) into one folder.

    python presentation/twin/build.py OUTPUT_DIR

The folder uses only relative URLs, so it can be served at any subpath such as /last/.
"""

import argparse
import shutil
from pathlib import Path

TWIN = Path(__file__).resolve().parent
ASSETS = TWIN.parent / "assets"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="New directory for the site")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    for name in ("index.html", "style.css", "app.js"):
        shutil.copyfile(TWIN / name, args.output / name)
    shutil.copytree(ASSETS, args.output / "data")
    print(f"Built twin site in {args.output}")


if __name__ == "__main__":
    main()
