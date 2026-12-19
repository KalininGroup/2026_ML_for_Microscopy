"""Single entry point. Run from anywhere with Python 3.11 or newer and a C compiler (Linux, macOS, or Windows with WSL).

  python run.py data      download the PFM series from Zenodo (about 300 MB), check and extract them
  python run.py test      check the C solver against known results (no data needed)
  python run.py figures   image analysis, then all figures and numbers of the summary (uses the stored model fit)
  python run.py verify    repeat the best simulation and compare it with the stored one
  python run.py ml        machine-learning test (needs xgboost)
  python run.py fit       repeat the full model fit (about 830 simulations; 28 min on 96 cores)
  python run.py all       data, test, figures, verify
"""
import hashlib
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW, PROCESSED = ROOT / "data" / "raw", ROOT / "data" / "processed"
URL = "https://zenodo.org/api/records/23320090/files/{}%20Series.zip/content"
SERIES = {  # frames, md5 of the zip file
    "CC": (81, "925ad3c3d594c9c47ab694e4c5a728b2"),
    "DD": (80, "6798cbc084cd47f49c812f5e49072723"),
    "HH": (39, "18c13c2049b63f5d8c6fabeb5c5551f9"),
}
FIT = "model_grain.npz"


def script(path, *args):
    print(f"\n=== {path} {' '.join(args)}", flush=True)
    start = time.time()
    subprocess.run([sys.executable, str(ROOT / path), *args], check=True, env={**os.environ, "MPLBACKEND": "Agg"})
    print(f"=== done in {time.time() - start:.0f} s", flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def data():
    """Files that are already there are kept as they are."""
    for tag, (frames, checksum) in SERIES.items():
        folder, archive = RAW / tag, RAW / f"{tag} Series.zip"
        if len(list(folder.glob("*.ibw"))) == frames:
            print(f"{tag}: {frames} frames present")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            print(f"{tag}: downloading", flush=True)
            part = archive.with_suffix(".part")
            with urllib.request.urlopen(URL.format(tag)) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
            part.rename(archive)
        if md5(archive) != checksum:
            sys.exit(f"{archive}: wrong checksum. Delete the file and run this step again.")
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                base = Path(name).name
                if base.endswith(".ibw") and not base.startswith(".") and not (folder / base).exists():
                    with z.open(name) as a, open(folder / base, "wb") as b:
                        shutil.copyfileobj(a, b)
        found = len(list(folder.glob("*.ibw")))
        if found != frames:
            sys.exit(f"{tag}: found {found} frames, expected {frames}")
        print(f"{tag}: {frames} frames extracted")


def need_data():
    if any(len(list((RAW / t).glob("*.ibw"))) != n for t, (n, _) in SERIES.items()):
        sys.exit("The PFM series are missing. Run: python run.py data")


def prepare():
    """Arrays and maps that the later steps read; skipped when present."""
    need_data()
    if not (PROCESSED / "HH_meta.csv").exists():
        script("src/load.py")
    if not (PROCESSED / "HH_switching.npz").exists():
        script("src/switching.py")
    if not all((PROCESSED / f"{t}_boundaries.npy").exists() for t in ("HH", "CC")):
        script("src/boundaries.py")
    if not (PROCESSED / FIT).exists():
        shutil.copy(ROOT / "results" / FIT, PROCESSED / FIT)


def test():
    script("solver/test_tdgl.py")


def figures():
    prepare()
    for s in ("quicklook", "switching", "boundaries", "microstructure_stats"):
        script(f"src/{s}.py")
    script("src/model_grain.py", "--plot-only")
    script("src/creep.py")


def verify():
    prepare()
    script("src/verify.py")


def ml():
    prepare()
    script("src/predict_ml.py")


def fit():
    prepare()
    script("src/model_grain.py")


def everything():
    data()
    test()
    figures()
    verify()


STEPS = {"data": data, "test": test, "figures": figures, "verify": verify, "ml": ml, "fit": fit, "all": everything}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        sys.exit(__doc__)
    STEPS[sys.argv[1]]()
