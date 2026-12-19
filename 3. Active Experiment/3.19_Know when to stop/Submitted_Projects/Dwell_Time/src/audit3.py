import json, itertools, numpy as np, pandas as pd, cv2
from PIL import Image
from v3lib import dev_units, load
# (b) exact missing units: expected 12 regions x instrument x voltage
regions = [f"{s}_{k}_{e}" for s in ("AsCast", "Q980_0h_WC", "Q980_9h_AC") for k in ("Detail", "Overview") for e in ("Nital", "Vilella")]
have = {(u["inst"], u["region"], u["voltage"]) for u in dev_units() + load("lockbox")}
miss = [(i, r, v) for i in ("Helios", "Zeiss", "VEGA3", "HeliosG4") for r in regions for v in (5000, 10000, 20000) if (i, r, v) not in have]
meta = pd.read_excel("../michack3-reliable-sem/data/raw/Metadata_All_Samples.xlsx"); meta = meta[meta.Detector == "BSE"]
name = {"Helios": "Helios NanoLab", "Zeiss": "Zeiss Gemini", "VEGA3": "VEGA3 XMH", "HeliosG4": "Helios G4 PFIB CXe"}
print("(b) missing acquisition units:")
for i, r, v in miss:
    s, k, e = r.rsplit("_", 2)
    g = meta[(meta.SEM == name[i]) & (meta.Sample == s) & (meta.Kind == k) & (meta.Etching == e) & (meta.Voltage == v)]
    print(f"   {i:9s} {r:28s} {v//1000:2d} kV : BSE dwell categories present in archive metadata = {sorted(g['Dwell Time cat'].tolist()) or 'none'}")
# (d) phase-interior separability carbide vs retained austenite and carbide vs rest; raw vs normalised; erosion 0 / 0.2 um
R = "../michack3-reliable-sem/data/raw"; D = "extra/dev"
PX = {"Detail": 0.0192308, "Overview": 0.104167}
m = meta[(meta["Dwell Time cat"] == "low") & (~meta.SEM.str.startswith("Helios G4"))]
rows = []
def Dstat(x, y):
    return abs(x.mean() - y.mean()) / np.sqrt((x.var() + y.var()) / 2)
def overlap(x, y):
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max()); b = np.linspace(lo, hi, 101)
    p, _ = np.histogram(x, b, density=True); q, _ = np.histogram(y, b, density=True); return float(np.minimum(p, q).sum() * (b[1] - b[0]))
for _, r in m.iterrows():
    fid = int(r["File Name"]); base = R if (r.SEM == "Helios NanoLab" and r.Voltage == 10000) else D
    try:
        raw = np.asarray(Image.open(f"{base}/Images/{fid}.png").convert("L")).astype(np.float32)
        mk = np.asarray(Image.open(f"{base}/Masks/{fid}_Mask.png").convert("RGB"))
    except FileNotFoundError:
        continue
    h, w = raw.shape; s0 = min(1024, h, w); t, l = (h - s0) // 2, (w - s0) // 2; raw = raw[t:t+s0, l:l+s0]; mk = mk[t:t+s0, l:l+s0]
    lo, hi = np.percentile(raw, [1, 99]); nrm = np.clip((raw - lo) / (hi - lo + 1e-6), 0, 1)
    p = PX[r.Kind]; carb = np.all(mk == (255, 0, 255), -1); ra = np.all(mk == (247, 148, 29), -1)
    for er_um in (0.0, 0.2):
        k = int(round(er_um / p))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1)) if k else None
        ero = (lambda x: cv2.erode(x.astype(np.uint8), ker).astype(bool)) if k else (lambda x: x)
        c, rest, a = ero(carb), ero(~carb), ero(ra)
        for nm, img in (("raw", raw), ("normalised", nrm)):
            sm = cv2.GaussianBlur(img, (0, 0), 0.45 / p)
            rec = dict(kV=r.Voltage // 1000, sample=r.Sample, erosion_um=er_um, intensity=nm, carb_kept=c.sum() / max(carb.sum(), 1),
                       D_rest=Dstat(sm[c], sm[rest]), O_rest=overlap(sm[c], sm[rest]))
            if a.sum() > 500 and c.sum() > 500:
                rec.update(D_RA=Dstat(sm[c], sm[a]), O_RA=overlap(sm[c], sm[a]))
            rows.append(rec)
df = pd.DataFrame(rows)
print("\n(d) carbide vs all other phases, median per-image statistic (low dwell, 0.45 um blur):")
print(df.groupby(["erosion_um", "intensity", "kV"])[["D_rest", "O_rest"]].median().round(2).unstack("kV").to_string())
print("\n    carbide vs retained austenite (quenched specimen only):")
print(df[df["sample"] == "Q980_0h_WC"].groupby(["erosion_um", "intensity", "kV"])[["D_RA", "O_RA"]].median().round(2).unstack("kV").to_string())
print("\n    carbide area kept after 0.2 um erosion, median:", round(df[df.erosion_um == 0.2].carb_kept.median(), 2))
df.to_csv("separability_robust.csv", index=False)
