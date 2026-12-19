"""Download the SEM-FASTGym V1.0 images (about 2.6 GB) into data/sem_fastgym_v1, where serve.py looks first.

Uses the benchmark's own downloader (zzy-kevin/SEM-FASTGym, scripts/download_dataset.py), which fetches the
zip from Zenodo (DOI 10.5281/zenodo.25042491), checks its MD5 and unpacks it.

    python playground/get_data.py                      # download into data/sem_fastgym_v1
    python playground/get_data.py --dest FOLDER        # somewhere else (then: serve.py --data FOLDER)
    python playground/get_data.py --local-zip FILE     # unpack a SEM-FASTGym_v1.0.zip you already have
"""
import argparse
import importlib.util
import sys
from pathlib import Path

from setup_code import GYM, VENDOR, setup

DEFAULT = Path(__file__).resolve().parent.parent / "data" / "sem_fastgym_v1"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", type=Path, default=DEFAULT, help=f"where to put the images (default {DEFAULT})")
    ap.add_argument("--local-zip", type=Path, help="unpack this SEM-FASTGym_v1.0.zip instead of downloading")
    ap.add_argument("--keep-zip", action="store_true", help="keep the zip after unpacking")
    a = ap.parse_args()
    extra = "" if a.dest.resolve() == DEFAULT else f" --data {a.dest}"
    if (a.dest / "volumes.csv").is_file() and any(a.dest.glob("vol_*/dataset_labels.csv")):
        print(f"The images are already in {a.dest}. Start the playground with:\n\n    python playground/serve.py{extra}\n")
        return
    setup()                                            # fetches the benchmark code, downloader included
    script = VENDOR / GYM[0] / "scripts" / "download_dataset.py"
    spec = importlib.util.spec_from_file_location("download_dataset", script)
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    argv = ["--dest", str(a.dest)] + (["--local-zip", str(a.local_zip)] if a.local_zip else []) + (["--keep-zip"] if a.keep_zip else [])
    code = dl.main(argv)
    if code:
        sys.exit(code)
    print(f"\nDone. Start the playground with:\n\n    python playground/serve.py{extra}\n")


if __name__ == "__main__":
    main()
