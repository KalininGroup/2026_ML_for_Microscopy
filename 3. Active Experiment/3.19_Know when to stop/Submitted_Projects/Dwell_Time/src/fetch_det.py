"""Fetch low-dwell SE and InLens images (no masks; masks are shared per region) for all instruments."""
import sys, json, time, zipfile
from pathlib import Path
import pandas as pd
sys.path.insert(0, "../michack3-reliable-sem/src")
from reliable_sem.download import HTTPRangeReader
ROOT = Path("../michack3-reliable-sem")
src = json.loads((ROOT / "data/source.json").read_text())
meta = pd.read_excel(ROOT / "data/raw/Metadata_All_Samples.xlsx")
sel = meta[meta.Detector.isin(["SE", "InLens"]) & (meta["Dwell Time cat"] == "low")]
dest = Path("extra/det")
deadline = time.time() + float(sys.argv[1])
todo = [f"Images/{int(r['File Name'])}.png" for _, r in sel.iterrows()]
have_starter = {f"Images/{i}.png" for i in pd.read_csv(ROOT / "data/selection.csv").file_id}
todo = [m for m in todo if not (dest / m).exists() and not (m in have_starter and (ROOT / "data/raw" / m).exists())]
print("remaining", len(todo), flush=True)
remote = HTTPRangeReader(src["url"])
with remote, zipfile.ZipFile(remote) as z:
    for i, m in enumerate(todo, 1):
        if time.time() > deadline: print("time budget reached", flush=True); break
        try: data = z.read(z.getinfo(m))
        except KeyError: print("missing", m); continue
        (dest / m).parent.mkdir(parents=True, exist_ok=True); p = dest / (m + ".part"); p.write_bytes(data); p.rename(dest / m)
        if i % 25 == 0: print(i, "/", len(todo), flush=True)
print(f"transferred {remote.bytes_received/2**20:.0f} MiB", flush=True)
