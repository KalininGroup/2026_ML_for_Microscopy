"""Strict GIF reader matching task21_pfm.py, one frame at a time."""
import csv
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from matplotlib import colormaps
from scipy import ndimage as ndi

N = dict(CC=81, DD=80, HH=39)
SHAPE = (245, 246)
HASH = dict(CC="d953d285d958cb5142dbb19d7580d7092caaf78785f09ffeada33b01620311a4",
            DD="60983408c17e97a90e2915af32b4e174e57a3efcb8f8285243c0d13f422483ba",
            HH="e9809709f8dd97b6fb442585f5ee8d77323550b31512d1d31ef8c4babae3f30e",
            csv="a688b70e5442dea9ac840ea06ba9be3d1b26a02c05b107feae0341b72ca79440")
COLORS = (colormaps["twilight_shifted"](np.linspace(0, 1, 256))[:, :3]*255).astype("f")
PHASE = np.linspace(-90,270,256).astype("f")

def checked(path, key):
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH[key]:
        raise ValueError(f"input mismatch {path}")
    return path

def timing(root, tag, stop):
    with checked(root/"pfm_series_metadata.csv", "csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["series"] == tag][:stop]
    if [int(r["frame"]) for r in rows] != list(range(stop)):
        raise ValueError("metadata order")
    return rows

def frames(root, tag, stop):
    if not 1 <= stop <= N[tag]:
        raise ValueError("invalid prefix")
    with Image.open(checked(root/f"PZT_{tag}_series.gif",tag)) as gif:
        if gif.size != (1100,540):
            raise ValueError("wrong layout")
        for i in range(stop):
            gif.seek(i)
            pixels = np.asarray(gif.convert("RGB").crop((771,78,1017,323)), dtype=np.int32)
            keys, ids = np.unique(pixels @ np.array([65536,256,1],np.int32), return_inverse=True)
            palette = ((keys[:,None] >> [16,8,0]) & 255).astype("f")
            dist = ((palette[:,None] - COLORS)**2).sum(-1)
            yield PHASE[dist.argmin(1)][ids].reshape(SHAPE), gif.info.get("duration")

def threshold(prefix):
    return float(np.mean(np.percentile(prefix,[5,95])))

def mask(frame, t):
    return ndi.convolve((frame>t).astype("u1"), np.ones((5,5),"u1"), mode="reflect") >= 13

