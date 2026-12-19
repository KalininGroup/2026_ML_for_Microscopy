"""Download the public challenge 2.2 data (KalininGroup/2026_ML_for_Microscopy) into this folder."""
import urllib.request
from pathlib import Path
from urllib.parse import quote

BASE = ("https://github.com/KalininGroup/2026_ML_for_Microscopy/raw/main/"
        + quote("2. Physics Discovery/2.2 Graphen Force-Field Discovery/data") + "/")
HERE = Path(__file__).resolve().parent
for f in ["3DStack13-1-coord.npy", "3DStack13-1-exp.npy"]:
    if not (HERE / f).exists():
        print("downloading", f); urllib.request.urlretrieve(BASE + f, HERE / f)
print("data in", HERE)
