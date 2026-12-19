# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""EXPLORATORY: measures the physics of the 774 images of the full dataset (uses masks to look, validates nothing)."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

RAIZ = Path(__file__).resolve().parent.parent
DS = RAIZ / "repos/michack3-reliable-sem/data/full/HCCI_Dataset"
XLSX = RAIZ / "repos/michack3-reliable-sem/data/raw/Metadata_All_Samples.xlsx"
OUT = RAIZ / "benchmark/results/patrones"


def otsu(v):
    h, e = np.histogram(v, bins=256)
    c = (e[:-1] + e[1:]) / 2
    w = np.cumsum(h) / h.sum()
    mu = np.cumsum(h * c) / h.sum()
    s = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return c[np.argmax(s)]


def medir(meta):
    i = str(int(float(meta["File Name"])))
    try:
        a = np.asarray(Image.open(DS / "Images" / f"{i}.png").convert("RGB"))[..., 0].astype(np.float32)
        m = np.all(np.asarray(Image.open(DS / "Masks" / f"{i}_Mask.png").convert("RGB")) == (255, 0, 255), axis=-1)
    except FileNotFoundError:
        return None
    if a.shape != m.shape:
        return None
    lo, hi = np.percentile(a, [1, 99])
    s = gaussian_filter(np.clip((a - lo) / max(hi - lo, 1), 0, 1), 1)
    px = float(meta["Pixel Size"])
    r = int(np.clip(round(0.15e-6 / px), 2, 15))          # edge band of ~0.15 um
    dentro = binary_erosion(m, iterations=r)
    fuera = ~binary_dilation(m, iterations=r)
    banda = ~dentro & ~fuera
    if dentro.sum() < 500 or fuera.sum() < 500:
        return None
    c, f = s[dentro], s[fuera]
    mc, mf, sc, sf = c.mean(), f.mean(), c.std(), f.std()
    osc = s < otsu(s)
    liso = np.sqrt(np.maximum(gaussian_filter(s * s, 3) - gaussian_filter(s, 3) ** 2, 0))
    # --- without mask: what could be known about a new image ---
    wo, mo, mc_ = osc.mean(), s[osc].mean() if osc.any() else 0, s[~osc].mean() if (~osc).any() else 1
    eta = wo * (1 - wo) * (mc_ - mo) ** 2 / max(s.var(), 1e-9)                 # how "two-tone" it is
    h = gaussian_filter(np.histogram(s, bins=128, range=(0, 1))[0].astype(float), 2)
    t_ = int(np.clip(otsu(s) * 128, 3, 124))
    valle = 1 - h[t_] / max(min(h[:t_].max(), h[t_:].max()), 1)                # depth of the valley
    li_o = np.median(liso[osc]) if osc.any() else 0
    li_c = np.median(liso[~osc]) if (~osc).any() else 1
    negro = s < 0.5 * mo                                                       # very black third tone
    return {"sm_eta": eta, "sm_valle": max(valle, 0), "sm_rugosidad": li_c / max(li_o, 1e-6),
            "sm_negro": 100 * negro.mean(), "sm_oscuro": 100 * wo, "id": i, "muestra": meta["Sample"], "sem": meta["SEM"], "detector": meta["Detector"],
            "voltaje": int(float(meta["Voltage"])) // 1000, "aumento": int(float(meta["Magnification"])),
            "ataque": meta["Etching"], "tipo": meta["Kind"], "dwell": meta["Dwell Time cat"],
            "px_nm": px * 1e9, "carburo": 100 * m.mean(), "oscuro": 100 * osc.mean(),
            "desfase": 100 * (m.mean() - osc.mean()), "iou_otsu": (osc & m).sum() / max((osc | m).sum(), 1),
            "separacion": (mf - mc) / np.sqrt((sc ** 2 + sf ** 2) / 2 + 1e-9),
            "surco": (mc - np.percentile(s[banda], 20)) / (abs(mf - mc) + 0.05),     # edge blacker than the carbide
            "negro_extra": 100 * (s < mc - 2 * sc).mean(),                            # third tone
            "fondo_oscuro": 100 * (f < mc + sc).mean(),                               # matrix that looks like carbide
            "rugosidad": np.median(liso[fuera]) / max(np.median(liso[dentro]), 1e-6),  # >1: carbide smoother
            "borde_um": (m ^ binary_erosion(m)).sum() / max(m.sum() * px * 1e6, 1e-9)}  # edge per area (1/um)


if __name__ == "__main__":
    wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
    filas = list(wb.worksheets[0].iter_rows(values_only=True))
    metas = [dict(zip(filas[0], r)) for r in filas[1:] if r[0] is not None]
    with ProcessPoolExecutor(8) as ex:
        res = [x for x in ex.map(medir, metas, chunksize=4) if x]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "fisica.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    print(len(res), "imágenes medidas de", len(metas))
