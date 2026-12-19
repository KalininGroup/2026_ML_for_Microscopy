import json
import urllib.request
from pathlib import Path

# --- settings ---
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "wse2"
REPO = "gary23ai/EMSeek"
REV = "8f4a987c78af743098459e5d467f2c1b5f5c11b3"
FOLDER = "atomic_defects/WSe2"
API = "https://huggingface.co/api/datasets/%s/tree/%s/%s?recursive=true&limit=1000"
URL = "https://huggingface.co/datasets/%s/resolve/%s/%s"

# --- list the pinned revision ---
listing = json.loads(urllib.request.urlopen(API % (REPO, REV, FOLDER)).read())
files = [f for f in listing if f["type"] == "file"]
print(len(files), "files at revision", REV[:7])

# --- download anything missing or of the wrong size ---
for f in files:
    target = OUT / f["path"].replace(FOLDER + "/", "")
    if target.exists() and target.stat().st_size == f["size"]:
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(urllib.request.urlopen(URL % (REPO, REV, f["path"])).read())
    assert target.stat().st_size == f["size"], f["path"]
    print("got", f["path"])
print("data ready in", OUT)
