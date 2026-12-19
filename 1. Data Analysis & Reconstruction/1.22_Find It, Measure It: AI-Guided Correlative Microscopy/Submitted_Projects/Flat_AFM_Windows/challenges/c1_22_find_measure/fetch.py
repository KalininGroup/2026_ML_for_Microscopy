"""Download the official package (887 MB, no account needed) and unpack it into data/1.22/{brass,polymer,wire,wire_supp}."""

import glob
import os
import shutil
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "physics"))
from fsdata import ROOT

URL = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FIND_MEASURE_URL", "")).strip()
if not URL:
    sys.exit(
        "Missing download link. Take the link of the FusionScope package from the page of challenge 1.22 of the hackathon board, "
        "then run: python3 fetch.py <link>   (or set FIND_MEASURE_URL). With Dropbox, the link must end in dl=1."
    )
PARTS = {"Brass": "brass", "Polymer": "polymer", "Superconducting_Wire": "wire", "Wire_EDS": "wire_supp"}

os.makedirs(ROOT, exist_ok=True)
if all(os.path.isdir(f"{ROOT}/{v}") for v in PARTS.values()):
    sys.exit("data already there")
tmp = f"{ROOT}/_tmp"
os.makedirs(tmp, exist_ok=True)
with urllib.request.urlopen(URL) as r, open(f"{tmp}/all.zip", "wb") as f:
    shutil.copyfileobj(r, f)
with zipfile.ZipFile(f"{tmp}/all.zip") as z:
    for n in z.namelist():
        if n.endswith(".zip"):
            z.extract(n, tmp)
for z in glob.glob(f"{tmp}/*_*.zip"):
    dst = next(v for k, v in PARTS.items() if k in os.path.basename(z))
    with zipfile.ZipFile(z) as f:
        names = [n for n in f.namelist() if not n.endswith(".fsexp")]  # the full instrument files are not used
        f.extractall(f"{tmp}/{dst}", names)
    top = os.listdir(f"{tmp}/{dst}")
    src = f"{tmp}/{dst}/{top[0]}" if len(top) == 1 else f"{tmp}/{dst}"
    if not os.path.isdir(f"{ROOT}/{dst}"):
        shutil.move(src, f"{ROOT}/{dst}")
shutil.rmtree(tmp)
print("ready:", sorted(os.listdir(ROOT)))
