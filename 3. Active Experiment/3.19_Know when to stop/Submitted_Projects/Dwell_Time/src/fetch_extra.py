"""Resumable fetch of BSE low/high images + masks for all SEM/voltage combinations except the
starter's Helios NanoLab 10 kV subset. Helios G4 PFIB files go to a separate lockbox folder."""
import sys, json, time, zipfile
from pathlib import Path
import pandas as pd
sys.path.insert(0, "../michack3-reliable-sem/src")
from reliable_sem.download import HTTPRangeReader
ROOT = Path("../michack3-reliable-sem")
src = json.loads((ROOT / "data/source.json").read_text())
meta = pd.read_excel(ROOT / "data/raw/Metadata_All_Samples.xlsx")
sel = meta[(meta.Detector == "BSE") & ~((meta.SEM == "Helios NanoLab") & (meta.Voltage == 10000))]
out = {"dev": Path("extra/dev"), "lock": Path("extra/lockbox")}
deadline = time.time() + float(sys.argv[1]) if len(sys.argv) > 1 else 1e18
todo = []
for _, r in sel.iterrows():
    dest = out["lock" if r.SEM.startswith("Helios G4") else "dev"]
    for m in (f"Images/{int(r['File Name'])}.png", f"Masks/{int(r['File Name'])}_Mask.png"):
        if not (dest / m).exists():
            todo.append((dest, m))
print("remaining", len(todo), flush=True)
remote = HTTPRangeReader(src["url"])
with remote, zipfile.ZipFile(remote) as z:
    for i, (dest, m) in enumerate(todo, 1):
        if time.time() > deadline:
            print("time budget reached", flush=True); break
        try:
            data = z.read(z.getinfo(m))
        except KeyError:
            print("missing in archive:", m, flush=True); continue
        (dest / m).parent.mkdir(parents=True, exist_ok=True)
        tmp = dest / (m + ".part"); tmp.write_bytes(data); tmp.rename(dest / m)
        if i % 20 == 0: print(i, "/", len(todo), m, flush=True)
print(f"transferred {remote.bytes_received/2**20:.0f} MiB", flush=True)
