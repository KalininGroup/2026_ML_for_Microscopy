"""Second-detector features: for every unit (instrument, region, voltage) and detector in {SE, InLens}, the cheap
(low-dwell) image is registered to the same region frame (same mask), so the same 1024 centre crop applies.
Per detector image: dark and bright two-class fractions at each physical blur, and its bracket width.
Polarity (whether carbide is the dark or bright class) is NOT decided here; it is fitted on training data later."""
import json
import numpy as np, pandas as pd, cv2
from PIL import Image
from skimage.filters import threshold_otsu, threshold_multiotsu

R = "../michack3-reliable-sem/data/raw"; DET = "extra/det"
PX = {"Detail": 0.0192308, "Overview": 0.104167}
SIG = [0.3, 0.45, 0.65, 1.0]
meta = pd.read_excel(f"{R}/Metadata_All_Samples.xlsx")
sel = meta[meta.Detector.isin(["SE", "InLens"]) & (meta["Dwell Time cat"] == "low")]
out = {}
for _, r in sel.iterrows():
    fid = int(r["File Name"])
    path = None
    for base in (DET, R):
        try:
            Image.open(f"{base}/Images/{fid}.png").close(); path = f"{base}/Images/{fid}.png"; break
        except FileNotFoundError:
            pass
    if path is None:
        continue
    im = np.asarray(Image.open(path).convert("L")).astype(np.float32)
    h, w = im.shape; s0 = min(1024, h, w); t, l = (h - s0) // 2, (w - s0) // 2; im = im[t:t + s0, l:l + s0]
    lo, hi = np.percentile(im, [1, 99]); im = np.clip((im - lo) / (hi - lo + 1e-6), 0, 1)
    p = PX[r.Kind]; rec = {}
    for s in SIG:
        sm = cv2.GaussianBlur(im, (0, 0), s / p)
        t2 = threshold_otsu(sm); t3 = threshold_multiotsu(sm, 3)
        rec[f"dark_{s}"] = float((sm < t2).mean()); rec[f"bright_{s}"] = float((sm >= t2).mean())
        rec[f"dark3_{s}"] = float((sm < t3[0]).mean()); rec[f"bright3_{s}"] = float((sm >= t3[1]).mean())
    inst = r.SEM.split()[0] + ("G4" if "G4" in r.SEM else "")
    region = f"{r.Sample}_{r.Kind}_{r.Etching}"
    out[f"{inst}|{region}|{int(r.Voltage)}|{r.Detector}"] = rec
json.dump(out, open("det_feats.json", "w"))
print(len(out), "detector images processed")
