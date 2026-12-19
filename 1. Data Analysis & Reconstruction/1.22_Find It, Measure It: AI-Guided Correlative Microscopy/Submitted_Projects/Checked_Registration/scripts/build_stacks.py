"""Put every channel of a field on one grid, with the measured registration applied.

Output: ``data/derived/stacks/<field>.npz`` (channels as [rows, cols] float arrays, NaN where a
channel has no data) and ``<field>.json`` (pixel size, source and frame of each channel, the
shifts applied and their sources, provenance). Raw data is only read.

Fields: ``brass``, ``polymer_fine``, ``polymer_broad`` (SEM frame, 1000 px binned to 250),
``wire60`` (the 60 um SE frame, 250 px) and ``wire20`` (the AFM footprint inside it, 250 px).

Run:  PYTHONPATH=src python scripts/build_stacks.py data/raw [--out data/derived/stacks]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from register_fields import FIELDS, extent
from scipy import ndimage

from corrscope import provenance, register

BIN = 4
# AFM shifts in SEM pixels (dy, dx) on top of the stated placement
AFM_SHIFT = {"brass": (-28, 84),          # brass_slope_fit.py, on top of the package's feature-aligned map
             "polymer_fine": (-100, 68),  # register_fields.py, on top of the stored scan coordinates
             "polymer_broad": (-20, 60)}  # register_fields.py
# register_fields.py: the retrace maps sit at a slightly different shift (scan-direction lag)
AFM_RETRACE_SHIFT = {"brass": (-28, 84), "polymer_fine": (-100, 80), "polymer_broad": (-20, 64)}
# register_extra.py: EDS frame against the SEM frame, in SEM pixels (brass) and in um (wire)
BRASS_EDS_SHIFT = (66, 154)
POLYMER_FINE_SE_SHIFT = (4, -12)  # register_extra.py: the 7.5 kV SE image against the BSD frame, SEM pixels
# Registration error of each frame against the SEM frame, in pixels of the stack grid (register_extra.py):
# AFM from the disagreement of the two halves of the field, EDS from two independent estimates.
REGISTRATION_PX = {"brass": {"afm": 3, "eds": 6}, "polymer_fine": {"afm": 3, "eds": 0}, "polymer_broad": {"afm": 1},
                   "wire60": {"afm": 1, "eds": 1}, "wire20": {"afm": 2, "eds": 2}}
WIRE_EDS_SHIFT_UM = (0.60, 1.44)
# register_extra.py: both wire AFM files cover 20 um; centre of that footprint in the EDS frame, in um (y, x)
WIRE_AFM_CENTRE_IN_EDS_UM = (27.66, 27.54)
WIRE_AFM_WIDTH_UM = 20.0
LINES_EV = {"cu": 8046, "zn": 8637, "c": 277, "o": 525, "al": 1487}


def read(path: Path) -> np.ndarray:
    return tifffile.imread(path).astype(float)


def box(y0: float, x0: float, height: float, width: float) -> dict:
    return {"xStart": x0, "xEnd": x0 + width, "yStart": y0, "yEnd": y0 + height}


def window(cube: np.ndarray, energy: np.ndarray, line: str, half_width: float = 100.0) -> np.ndarray:
    return cube[:, :, np.abs(energy - LINES_EV[line]) <= half_width].sum(axis=2)


def bsd_channels(quad: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Composition-like sum and relief-like share differences of opposite quadrants (pairs from brass_slope_fit.py)."""
    shares = register.quadrant_shares(quad)
    d1, d2 = shares["NE"] - shares["NW"], shares["SW"] - shares["SE"]
    fine = [ndimage.gaussian_filter(np.nan_to_num(d, nan=float(np.nanmedian(d))), 2.0) for d in (d1, d2)]
    slope_abs = np.hypot(fine[0] - np.median(fine[0]), fine[1] - np.median(fine[1]))
    slope_abs[~np.isfinite(d1)] = np.nan
    return {"bsd_sum": register.bin_mean(sum(quad.values()), BIN), "bsd_d1": register.bin_mean(d1, BIN),
            "bsd_d2": register.bin_mean(d2, BIN), "bsd_slope_abs": register.bin_mean(slope_abs, BIN)}


def on_grid(a: np.ndarray, a_extent: dict, sem_extent: dict, shift: tuple[int, int] = (0, 0), n: int = 1000) -> np.ndarray:
    return register.bin_mean(register.shift_map(register.place(a, a_extent, (n, n), sem_extent), *shift), BIN)


def sem_field(name: str, raw: Path) -> tuple[dict, dict]:
    spec = FIELDS[name]
    folder = next(iter(sorted(raw.glob(spec["dir"]))))
    quad = {q.upper(): read(folder / spec["quadrants"].format(q=q)) for q in spec["q"]}
    sem_extent = extent((folder / spec["quadrants"].format(q=spec["q"][0])).with_suffix(".json"))
    ch = bsd_channels(quad)
    frame = dict.fromkeys(ch, "sem")
    saved = {"brass": ("composition_processed.tif", "sem_secondary_electron.tif"),
             "polymer_fine": ("bsd_composition.tif", "sem_se_15kV.tif"),
             "polymer_broad": ("bsd_composition_broad.tif", "sem_se_broad.tif")}[name]
    ch["bsd_comp_saved"] = register.bin_mean(read(folder / saved[0]), BIN)
    ch["bsd_height_saved"] = register.bin_mean(read(folder / spec["saved_height"]), BIN)
    ch["se"] = register.bin_mean(read(folder / saved[1]), BIN)
    if name == "polymer_fine":  # the 15 kV image shows no structure; the 7.5 kV image is the SE channel here
        ch["se_15kV"] = ch["se"]
        ch["se"] = register.bin_mean(register.shift_map(read(folder / "sem_se_7p5kV.tif"), *POLYMER_FINE_SE_SHIFT), BIN)
    frame.update(dict.fromkeys(set(ch) - set(frame), "sem"))
    shift = AFM_SHIFT[name]
    for key, afm_file in zip(("afm", "afm_retrace"), spec["afm"], strict=True):
        own = shift if key == "afm" else AFM_RETRACE_SHIFT[name]
        if name == "brass":
            aligned = np.load(folder / f"{Path(afm_file).stem}_feature_aligned_to_sem.npy").astype(float)
            ch[key] = register.bin_mean(register.shift_map(aligned, *own), BIN)
        else:
            ch[key] = on_grid(read(folder / afm_file), extent((folder / afm_file).with_suffix(".json")), sem_extent, own)
        frame[key] = "afm"
    if name.startswith("polymer"):
        for kind in ("stiffness", "adhesion"):
            for scan, suffix in (("trace", ""), ("retrace", "_retrace")):
                path = folder / f"fire_{kind}_{scan}.tif"
                a = read(path)
                key = f"fire_{kind}{suffix}"
                ch[key] = on_grid(np.log10(a) if kind == "stiffness" else a, extent(path.with_suffix(".json")), sem_extent, shift)
                frame[key] = "afm"
    if name == "polymer_fine":
        for scan, suffix in (("trace", ""), ("retrace", "_retrace")):
            path = folder / f"fire_topography_{scan}_processed.tif"
            ch[f"fire_topography{suffix}"] = on_grid(read(path), extent(path.with_suffix(".json")), sem_extent, shift)
            frame[f"fire_topography{suffix}"] = "afm"
    eds_dir = folder.parent / "EDS"
    if eds_dir.exists():
        cube, energy = np.load(eds_dir / "eds_spectral_cube_counts.npy"), np.load(eds_dir / "eds_spectral_energy_eV.npy")
        eds_extent = extent(next(iter(sorted(eds_dir.glob("*map*.json")))))
        lines = ("cu", "zn") if name == "brass" else ("c", "o", "al")
        eds_shift = BRASS_EDS_SHIFT if name == "brass" else (0, 0)
        counts = {line: window(cube, energy, line) for line in lines} | {"total": cube.sum(axis=2)}
        if name == "brass":
            both = counts["cu"] + counts["zn"]
            share = counts["zn"] / both
            counts["zn_share"] = share
            counts["zn_share_sigma"] = np.sqrt(share * (1 - share) / both)  # binomial counting error per EDS pixel
        for line, a in counts.items():
            ch[f"eds_{line}"] = on_grid(a, eds_extent, sem_extent, eds_shift)
            frame[f"eds_{line}"] = "eds"
    pixel = (sem_extent["xEnd"] - sem_extent["xStart"]) / 1000 * BIN
    meta = {"pixel_um": round(pixel, 5), "frame": frame, "afm_shift_sem_px": list(shift), "afm_retrace_shift_sem_px": list(AFM_RETRACE_SHIFT[name]),
            "eds_shift_sem_px": list(BRASS_EDS_SHIFT) if name == "brass" else None,
            "eds_native_pixel_um": 40 / 90 if eds_dir.exists() else None,
            "notes": {"fire_stiffness": "log10 of the stored value; uncalibrated (sponsor)", "eds": "counts in +-100 eV windows of the cube"}}
    return ch, meta


def wire(raw: Path) -> dict[str, tuple[dict, dict]]:
    folder = next(iter(sorted(raw.glob("*Wire*/*/data/Superconducting_Wire/AFM_SEM_EDS"))))
    se = register.bin_mean(read(folder / "se_60um_4000px.tif"), 2)  # 30 nm
    eds = {e: read(folder / f"eds_{e}_60um_1000px.tif") for e in ("Cu", "Nb", "Sn", "Ta")}
    phase = read(folder / "afm_phase_retrace_20um_500px.tif")
    phase = np.angle(np.exp(1j * (phase - np.angle(np.exp(1j * phase).mean()))))  # unwrap around the circular mean
    afm = {"afm": read(folder / "afm_topography_retrace_20um_500px.tif"), "afm_repeat": read(folder / "afm_topography_retrace_60um_500px.tif"),
           "afm_phase": phase}
    dy, dx = WIRE_EDS_SHIFT_UM
    se_box, eds_box = box(0, 0, 60, 60), box(dy, dx, 60, 60)  # the SE frame is the reference
    half = WIRE_AFM_WIDTH_UM / 2
    afm_box = box(WIRE_AFM_CENTRE_IN_EDS_UM[0] + dy - half, WIRE_AFM_CENTRE_IN_EDS_UM[1] + dx - half, 2 * half, 2 * half)
    out = {}
    for name, target, n, b in (("wire60", se_box, 1000, 4), ("wire20", afm_box, 500, 2)):
        ch = {"se": register.bin_mean(register.place(se, se_box, (n, n), target), b)}
        frame = {"se": "sem"}
        for e, a in eds.items():
            ch[f"eds_{e.lower()}"] = register.bin_mean(register.place(a, eds_box, (n, n), target), b)
            frame[f"eds_{e.lower()}"] = "eds"
        for key, a in afm.items():
            ch[key] = register.bin_mean(register.place(a, afm_box, (n, n), target), b)
            frame[key] = "afm"
        meta = {"pixel_um": round((target["xEnd"] - target["xStart"]) / n * b, 5), "frame": frame,
                "eds_shift_um": [dy, dx], "afm_box_in_se_frame_um": afm_box, "eds_native_pixel_um": 0.06,
                "notes": {"afm_repeat": "the file labelled 60 um; it covers the same 20 um", "eds": "stored map intensity scaled 0 to 1, no counts"}}
        out[name] = (ch, meta)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/derived/stacks"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stacks = {name: sem_field(name, args.raw) for name in FIELDS} | wire(args.raw)
    for name, (ch, meta) in stacks.items():
        np.savez_compressed(args.out / f"{name}.npz", **{k: v.astype(np.float32) for k, v in ch.items()})
        meta["coverage"] = {k: round(float(np.isfinite(v).mean()), 4) for k, v in ch.items()}
        meta["shape"] = list(next(iter(ch.values())).shape)
        meta["registration_px"] = REGISTRATION_PX[name]
        meta["provenance"] = provenance.collect({"script": "scripts/build_stacks.py", "raw": str(args.raw)})
        (args.out / f"{name}.json").write_text(json.dumps(meta, indent=1))
        print(name, meta["shape"], meta["pixel_um"], json.dumps(meta["coverage"]), flush=True)


if __name__ == "__main__":
    main()
