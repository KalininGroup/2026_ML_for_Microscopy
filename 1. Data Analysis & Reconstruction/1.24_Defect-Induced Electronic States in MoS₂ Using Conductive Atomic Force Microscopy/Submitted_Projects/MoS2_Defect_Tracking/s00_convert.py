import glob
import json
import os
import re
import numpy as np
from igor2 import binarywave as bw

# --- settings ---
SRC = "ML-SPM Hackathon 3 Sets"      # unzipped Box folder (Dataset 1..4 with .ibw files)
OUT = "data"
KEYS = ["ScanSize", "ScanRate", "ScanAngle", "SurfaceVoltage", "TipVoltage", "Setpoint",
        "Date", "Time", "ScanDown", "XOffset", "YOffset", "ImagingMode"]

os.makedirs(OUT, exist_ok=True)
for ds in sorted(glob.glob(os.path.join(SRC, "Dataset *"))):
    files = sorted(glob.glob(os.path.join(ds, "**", "*.ibw"), recursive=True))
    cur = []
    cur_r = []
    hgt = []
    meta = []
    for f in files:
        w = bw.load(f)["wave"]
        d = w["wData"]
        labels = [l.decode() for l in w["labels"][2] if l]
        note = w["note"].decode("latin1")
        m = {}
        for k in KEYS:
            hit = re.search(k + r":\s*([^\r\n]*)", note)
            m[k] = hit.group(1) if hit else None
        m["file"] = os.path.basename(f)
        meta.append(m)
        cur.append(d[:, :, labels.index("CurrentTrace")])
        cur_r.append(d[:, :, labels.index("CurrentRetrace")])
        hgt.append(d[:, :, labels.index("HeightTrace")])
    out = os.path.join(OUT, os.path.basename(ds).replace(" ", "_") + ".npz")
    np.savez_compressed(out, current_trace=np.array(cur), current_retrace=np.array(cur_r),
                        height_trace=np.array(hgt), meta=json.dumps(meta))
    print(out, len(files), "scans", meta[0]["SurfaceVoltage"], "->", meta[-1]["SurfaceVoltage"], "V")
