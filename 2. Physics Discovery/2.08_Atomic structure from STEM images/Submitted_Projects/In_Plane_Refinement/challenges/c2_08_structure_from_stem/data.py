"""Reads the 2.8 parquet files: image (256 x 256, 0-1 scale as stored), lattice (a, b, c, angles), species, fractional coordinates."""
import io, pathlib, re
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]


def parse(text):
    L = [l for l in text.replace("The miller index", "\nThe miller index").strip().split("\n") if l.strip()]
    abc, ang = (np.array(l.split(), float) for l in L[:2])
    el, x = [], []
    for l in L[2:]:
        m = re.match(r"\s*([A-Z][a-z]?)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+?)\.?\s*$", l)
        if m: el.append(m[1]); x.append([float(m[k]) for k in (2, 3, 4)])
    return dict(abc=abc, ang=ang, el=el, x=np.array(x))


def load(split):
    out = []
    for r in pq.read_table(ROOT / f"data/2.08/data/{split}-00000-of-00001.parquet").to_pylist():
        img = r["image"][0] if isinstance(r["image"], list) else r["image"]
        out.append(dict(id=r["id"], img=np.array(Image.open(io.BytesIO(img["bytes"])).convert("L")), formula=re.search(r"formula is (\w+)", r["question"])[1],
                        miller=re.search(r"index is \((.*?)\)", r["answer"])[1], **parse(r["answer"])))
    return out
