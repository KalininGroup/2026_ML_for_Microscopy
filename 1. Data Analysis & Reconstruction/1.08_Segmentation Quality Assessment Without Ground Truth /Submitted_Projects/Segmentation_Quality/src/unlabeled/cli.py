"""Command line: python main.py rank | evaluate | train | look | validate | check [FOLDER]"""
import argparse
import sys
from pathlib import Path

from . import device, readmes
from .config import RAW_DIR, RESULTS_DIR
from .pipeline import evaluate, rank_2d, rank_3d, train


def main():
    p = argparse.ArgumentParser(description="Rank segmentations without ground truth")
    p.add_argument("command", nargs="?", choices=["rank", "evaluate", "train", "look", "validate", "check", "maps"], default="rank")
    p.add_argument("folder", nargs="?", type=Path, default=RAW_DIR)
    p.add_argument("-o", "--output", type=Path, help="output folder")
    p.add_argument("-j", "--jobs", type=int, default=2,
                   help="parallel processes; each needs about 1.5 GB of memory (default: 2)")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="auto: CUDA GPU if available, else CPU (default: auto)")
    p.add_argument("--only", choices=["vesicles", "placenta", "lamellae"], help="run one dataset")
    args = p.parse_args()
    folder = args.folder.resolve()
    if not folder.is_dir():
        sys.exit(f"ERROR: folder not found: {folder}")
    try:
        print(device.choose(args.device))
    except RuntimeError as err:
        sys.exit(f"ERROR: {err}")
    out = args.output or RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "evaluate":
        evaluate(folder, out, args.jobs)
    elif args.command == "look":
        from .look import look
        if not look(folder, out, args.only):
            sys.exit(f"ERROR: no {args.only or 'challenge'} data found in {folder}")
    elif args.command == "validate":
        from .validation import validate
        validate(folder, out, args.only, args.jobs)
    elif args.command == "maps":
        from .maps import maps
        maps(folder, out, args.only)
    elif args.command == "check":
        from .check import check
        sys.exit(0 if check(folder, out) else 1)
    elif args.command == "train":
        train(folder, out, args.jobs, args.only)
    else:
        found = False
        for name, prefix in (("vesicles", "CryoET"), ("placenta", "WL")):
            if args.only in (None, name):
                found |= rank_3d(folder, out, prefix, args.jobs)
        if args.only in (None, "lamellae"):
            found |= rank_2d(folder, out, args.jobs)
        if not found:
            if not any(out.iterdir()):
                out.rmdir()
            sys.exit(f"ERROR: no {args.only or 'challenge'} data found in {folder}\n"
                     "Give the folder that contains the dataset, for example:\n"
                     '    python main.py rank "PATH_TO_DATA"\n'
                     'or put the datasets in data/raw (see data/raw/README.txt)')
    readmes.write_index(out)
    print(f"\nDone. Results in: {out}")
