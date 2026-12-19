"""Read the Asylum Research .ibw series and save them as numpy arrays.

Output, per series S in {CC, DD, HH}, in data/processed/:
  S_height.npy     (frames, ny, nx) float32, m
  S_amplitude.npy  (frames, ny, nx) float32, m
  S_phase.npy      (frames, ny, nx) float32, degrees, exactly as recorded
  S_meta.csv       one row per frame: bias (V), time (s), lock-in settings

Image convention: row = slow index y, column = fast index x of the Igor wave,
i.e. image[iy, ix] = wave[ix, iy]. Display with origin="lower".

Only numpy and pandas are needed. The Igor binary wave (version 5) layout is:
64-byte file header, 320-byte wave header, data (column-major), formula, note,
units, dimension labels.
"""
import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SERIES = {"CC": ("PZTSeriesCC", 81), "DD": ("PZTSeriesDD", 80), "HH": ("PZTSwitchingHH", 39)}
CHANNELS = {"height": "HeightRetrace", "amplitude": "AmplitudeRetrace", "phase": "PhaseRetrace"}
NOTE_KEYS = ["TipVoltage", "SurfaceVoltage", "PhaseOffset", "DriveAmplitude", "DriveFrequency",
             "ScanSize", "ScanRate", "ScanLines", "ScanAngle", "XOffset", "YOffset",
             "DeflectionSetpointVolts", "Seconds"]
DTYPES = {2: "<f4", 4: "<f8"}


def read_ibw(path):
    """Return (channels, note, pixel_size): dict of 2D images, dict of strings, m."""
    b = Path(path).read_bytes()
    head = struct.unpack("<hhiiii4i4iiii", b[:64])
    version, wfm_size, formula_size, note_size, data_units_size = (
        head[0], head[2], head[3], head[4], head[5])
    dim_units_size, dim_labels_size = head[6:10], head[10:14]
    if version != 5:
        raise ValueError(f"{path}: expected IBW version 5, got {version}")
    wave = b[64:384]
    npnts, wtype = struct.unpack("<ih", wave[12:18])
    nx, ny, nch, _ = struct.unpack("<4i", wave[68:84])
    pixel = struct.unpack("<d", wave[84:92])[0]
    if nx * ny * nch != npnts:
        raise ValueError(f"{path}: inconsistent dimensions")
    data = np.frombuffer(b, DTYPES[wtype], npnts, 384).reshape((nx, ny, nch), order="F")

    p = 64 + wfm_size + formula_size
    note = {}
    for line in b[p:p + note_size].decode("latin1").split("\r"):
        key, sep, value = line.partition(":")
        if sep:
            note.setdefault(key.strip(), value.strip())
    p += note_size + data_units_size + sum(dim_units_size) + sum(dim_labels_size[:2])
    raw = b[p:p + dim_labels_size[2]]
    # The first 32-byte label names the dimension itself, then one per channel.
    labels = [raw[i:i + 32].split(b"\0")[0].decode("latin1") for i in range(32, len(raw), 32)]
    return {name: data[:, :, k].T for k, name in enumerate(labels)}, note, pixel


def load_raw_series(tag):
    """Return (stacks, meta) for one series from the .ibw files."""
    prefix, expected = SERIES[tag]
    files = sorted((RAW / tag).glob(prefix + "*.ibw"),
                   key=lambda f: int(re.search(r"(\d+)\.ibw$", f.name).group(1)))
    if len(files) != expected:
        raise RuntimeError(f"{tag}: found {len(files)} frames, expected {expected}")
    stacks, rows = {c: [] for c in CHANNELS}, []
    for f in files:
        channels, note, pixel = read_ibw(f)
        for c, label in CHANNELS.items():
            stacks[c].append(channels[label])
        rows.append({"series": tag, "frame": int(re.search(r"(\d+)\.ibw$", f.name).group(1)),
                     "filename": f.name, "pixel_m": pixel,
                     **{k: float(note[k]) for k in NOTE_KEYS}})
    meta = pd.DataFrame(rows)
    meta.insert(3, "bias_V", meta["TipVoltage"] - meta["SurfaceVoltage"])
    meta.insert(4, "time_s", meta["Seconds"] - meta["Seconds"].iloc[0])
    return {c: np.stack(v).astype(np.float32) for c, v in stacks.items()}, meta


def load(tag):
    """Return (stacks, meta) for one series from data/processed/."""
    stacks = {c: np.load(PROCESSED / f"{tag}_{c}.npy") for c in CHANNELS}
    return stacks, pd.read_csv(PROCESSED / f"{tag}_meta.csv")


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for tag in SERIES:
        stacks, meta = load_raw_series(tag)
        for c, a in stacks.items():
            np.save(PROCESSED / f"{tag}_{c}.npy", a)
            print(f"{tag} {c:9s} {a.shape} min {a.min():.4g} max {a.max():.4g} "
                  f"non-finite {np.count_nonzero(~np.isfinite(a))}")
        meta.to_csv(PROCESSED / f"{tag}_meta.csv", index=False)


if __name__ == "__main__":
    main()
