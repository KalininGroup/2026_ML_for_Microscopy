"""Build the offline Plotly handout. No notebook execution, web server or CDN."""
import argparse
import base64
import gzip
import hashlib
from importlib.metadata import distribution
import json
import os

# Keep hundreds of small kriging solves inexpensive and reproducible.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import h5py
import numpy as np
from plotly.offline import get_plotlyjs

from src.afm.setup import REAL, RESULTS, ROOT, SHA
from viewer.replay import replay

TEMPLATES = ROOT / "viewer"
OUTPUT = ROOT / "submission" / "CoPc_Explorer.html"
CHANNELS = ("FrequencyShift", "Current")


def pack(arr):
    """Lossless float32 storage; group the byte lanes before gzip for portability."""
    lanes = np.ascontiguousarray(arr, dtype="<f4").view(np.uint8).reshape(-1, 4).T
    return base64.b64encode(gzip.compress(lanes.tobytes(), compresslevel=6, mtime=0)).decode("ascii")


def chunk_directory(d):
    # The optional browser reader is only for the exact SHA-pinned release.
    if (d.shape != (200, 200, 3001) or d.chunks != (40, 40, 64)
            or d.dtype.str != "<f4" or not d.shuffle or d.compression != "lzf"):
        raise ValueError("Incompatible storage layout")
    tiles = {}
    for i in range(d.id.get_num_chunks()):
        block = d.id.get_chunk_info(i)
        if block.filter_mask:
            raise ValueError("Unexpected skipped HDF5 filter")
        tiles[block.chunk_offset] = [block.byte_offset, block.size]
    return [tiles[(y, x, z)] for y in range(0, 200, 40) for x in range(0, 200, 40)
            for z in range(0, 3001, 64)]


def summarize(d):
    """Min, max, mean and population SD across the full field, one 64-level block at a time."""
    result = np.empty((4, d.shape[2]), dtype=float)
    for start in range(0, d.shape[2], d.chunks[2]):
        sl = slice(start, start + d.chunks[2])
        block = d[:, :, sl]
        a = block.reshape(-1, block.shape[-1])
        result[:, sl] = [a.min(0), a.max(0), a.mean(0, dtype=float), a.std(0, dtype=float)]
    return result.tolist()


def dataset():
    with REAL.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Not the expected CoPc release")
    with h5py.File(REAL, "r") as f:
        heights = f["Noise/FrequencyShift/zMeasured"][:]
        idx = np.rint(100*heights).astype(int)
        np.testing.assert_allclose(f["z"][idx], heights)
        channels = []
        for key in CHANNELS:
            d = f[key]
            noise = f["Noise/"+key]
            np.testing.assert_allclose(noise["zMeasured"][:], heights)
            channels.append(dict(
                planes=pack(np.stack([d[:, :, int(i)] for i in idx])),
                center=d[100, 100, :].tolist(), corner=d[20, 20, :].tolist(),
                stats=summarize(d), sigma=noise["sigmaMeasured"][:].tolist(),
                chunks=chunk_directory(d)))
        attrs = {k: np.asarray(v).tolist() for k, v in f.attrs.items() if k != "contact_email"}
        arrays = []
        def describe(name, obj):
            if isinstance(obj, h5py.Dataset):
                arrays.append(["/"+name, " × ".join(map(str, obj.shape)), str(obj.dtype)])
        f.visititems(describe)
    return dict(file=REAL.name, size=REAL.stat().st_size, hash=SHA, heights=idx.tolist(),
                channels=channels, attrs=attrs, arrays=arrays)


def benchmark():
    primary = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    rep = json.loads((RESULTS / "replication.json").read_text(encoding="utf-8"))
    methods = ("raster", "uniform", "fixed", "adaptive")
    groups = {k: primary["groups"]["real/noisy/"+k] for k in methods}
    study = dict(groups=groups, replication=rep["summary"], targets=primary["protocol"]["targets_meV"],
                 flat=primary["controls"]["flat_near_errors"]["real"])
    for name in ("decision", "balance", "robustness", "mismatch", "reuse"):
        path = RESULTS / (name + ".json")
        entry = json.loads(path.read_text(encoding="utf-8"))
        if name not in ("decision", "balance"):
            entry.pop("trials", None)
        study[name] = entry
    return study


def build(*, refresh=False):
    payload = dataset()
    payload["study"] = benchmark()
    payload["evidence"] = json.loads((RESULTS/"evidence.json").read_text(encoding="utf-8"))
    payload["replay"] = replay(payload["study"], refresh=refresh)
    html = (TEMPLATES / "index.html").read_text(encoding="utf-8")
    bundle = get_plotlyjs()
    license_text = distribution("plotly").read_text("licenses/LICENSE.txt")
    if not license_text or "</script" in bundle.lower():
        raise ValueError("Check Plotly license and inline script before distributing")
    for token, content in {
        "STYLES": (TEMPLATES / "style.css").read_text(encoding="utf-8"),
        "READER": (TEMPLATES / "reader.js").read_text(encoding="utf-8"),
        "REPLAY": (TEMPLATES / "replay.js").read_text(encoding="utf-8"),
        "EVIDENCE": (TEMPLATES / "evidence.js").read_text(encoding="utf-8"),
        "APP": (TEMPLATES / "app.js").read_text(encoding="utf-8"),
        "PLOTLY": "/*\n"+license_text+"\n*/\n"+bundle,
        "DATA": json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"),
    }.items():
        html = html.replace("{{"+token+"}}", content)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8", newline="\n")
    print(f"{OUTPUT.name}: {OUTPUT.stat().st_size/1e6:.2f} MB · {len(payload['heights'])} paired planes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-observations", action="store_true",
                        help="regenerate the curated replay input from the six primary fixed scan logs")
    build(refresh=parser.parse_args().refresh_observations)
