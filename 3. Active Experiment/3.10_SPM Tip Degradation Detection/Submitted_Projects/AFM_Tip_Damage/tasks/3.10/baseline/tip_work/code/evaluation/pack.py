"""Build a practice or organizer-encrypted split from a T-008 source manifest."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.row_container import create_key, pack_split, read_key


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("keygen").add_argument("path", type=Path)
    pack = commands.add_parser("pack")
    pack.add_argument("--manifest", required=True)
    pack.add_argument("--out", required=True)
    mode = pack.add_mutually_exclusive_group(required=True)
    mode.add_argument("--practice", action="store_true")
    mode.add_argument("--key-file", type=Path)
    args = parser.parse_args(argv)
    if args.command == "keygen":
        create_key(args.path)
    else:
        count = pack_split(args.manifest, args.out, read_key(args.key_file))
        print(f"{count} containers in {args.out}")


if __name__ == "__main__":
    main()
