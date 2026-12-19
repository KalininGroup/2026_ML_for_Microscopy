#!/usr/bin/env python
"""Step 1 data audit for the FusionScope "Find It, Measure It" challenge.

Walks the open-format exports for the three samples (Cu-Zn brass, PS/LDPE
polymer, Nb3Sn wire + the 2026-12-15 wire EDS supplement) and reports, for
every file:

  * TIFF  -> shape, dtype, NaN fraction, robust value range (sampled)
  * NPY   -> shape, dtype (header only, memory-mapped; no full read)
  * NPZ   -> member names, shapes, dtypes (header only; no decompression)
  * PNG/WEBP -> pixel size and mode
  * CSV   -> row count and header
  * JSON  -> key count, top-level keys, units, and a *normalised* scan
             geometry (origin / width / height / units / rotation / correlated
             flag) collected from whichever key layout the sidecar uses.

`.fsexp` containers are skipped by design. Raw arrays are never printed.

Outputs
  stdout                                 human-readable summary
  outputs/audit/audit_report.json        full machine-readable inventory
  outputs/audit/audit_summary.md         markdown version of the summary

Usage
  python scripts/01_audit_data.py [DATA_ROOT]
"""
from __future__ import annotations

import csv
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT / "Hackathon 3 - Quantum Design Challenge"
OUT_DIR = PROJECT / "outputs" / "audit"

SAMPLES = {
    "brass": "FusionScope_Hackathon_Brass_Dataset_20261202",
    "polymer": "FusionScope_Hackathon_Polymer_Dataset_20261202",
    "wire": "Wire_Dataset",
    "wire_eds_supplement": "Wire_EDS_Supplement_20261215",
}
SKIP_SUFFIXES = {".fsexp"}
SKIP_NAMES = {".DS_Store"}
GEOM_KEYS = ("regionXOrigin", "regionYOrigin", "regionWidth", "regionHeight",
             "regionUnits", "rotationAngle", "regionIsCorrelated", "regionName")
FLAT_GEOM = {"region_origin_x_um": "x0_um", "region_origin_y_um": "y0_um",
             "scan_width_um": "w_um", "scan_height_um": "h_um",
             "region_rotation_angle": "rot", "region_is_correlated_flag": "correlated",
             "region_name": "region_name", "shape_yx_pixels": "shape_yx"}
# Preferred order when several region dicts exist in one sidecar.
REGION_PREF = ("region", "region_info", "source_region_info")


# --------------------------------------------------------------------------- helpers
def short(v, n=90):
    s = json.dumps(v, default=str) if not isinstance(v, str) else v
    return s if len(s) <= n else s[: n - 3] + "..."


def iter_items(d, path=""):
    """Yield (dotted_path, key, value) for every node in a JSON tree."""
    if isinstance(d, dict):
        for k, v in d.items():
            p = f"{path}.{k}" if path else k
            yield p, k, v
            yield from iter_items(v, p)
    elif isinstance(d, list) and len(d) < 50:
        for i, v in enumerate(d):
            yield from iter_items(v, f"{path}[{i}]")


def count_leaves(d):
    if isinstance(d, dict):
        return sum(count_leaves(v) for v in d.values())
    if isinstance(d, list) and d and isinstance(d[0], (dict, list)):
        return sum(count_leaves(v) for v in d)
    return 1


def extract_geometry(js):
    """Return list of normalised region geometries found in a sidecar."""
    geoms = []
    # 1) dicts that carry regionXOrigin etc.
    for path, key, val in iter_items(js):
        if isinstance(val, dict) and "regionXOrigin" in val and "regionWidth" in val:
            g = {"path": path}
            g.update({k: val.get(k) for k in GEOM_KEYS})
            geoms.append(g)
    # 2) flat *_um layout (wire sidecars, channel tables)
    if isinstance(js, dict) and "scan_width_um" in js:
        geoms.append({"path": "<flat>", **{v: js.get(k) for k, v in FLAT_GEOM.items()}})
    for path, key, val in iter_items(js):
        if key == "channels" and isinstance(val, list):
            for i, ch in enumerate(val):
                if isinstance(ch, dict) and "scan_width_um" in ch:
                    geoms.append({"path": f"{path}[{i}]", "name": ch.get("name") or ch.get("file"),
                                  **{v: ch.get(k) for k, v in FLAT_GEOM.items()}})
    return geoms


def primary_geometry(geoms):
    for pref in REGION_PREF:
        for g in geoms:
            if g["path"] == pref or g["path"].endswith("." + pref):
                return g
    flat = [g for g in geoms if g["path"] == "<flat>"]
    if flat:
        return flat[0]
    return geoms[0] if len(geoms) == 1 else None


def fmt_geom(g):
    if g is None:
        return ""
    if "x0_um" in g:
        return (f"origin=({g['x0_um']}, {g['y0_um']}) um  size={g['w_um']}x{g['h_um']} um  "
                f"rot={g['rot']}  corr={g['correlated']}  region={g['region_name']!r}")
    return (f"origin=({g['regionXOrigin']}, {g['regionYOrigin']}) {g['regionUnits']}  "
            f"size={g['regionWidth']}x{g['regionHeight']} {g['regionUnits']}  "
            f"rot={g['rotationAngle']}  corr={g['regionIsCorrelated']}  region={g['regionName']!r}")


def json_units(js):
    out = {}
    if not isinstance(js, dict):
        return out
    for k in ("units", "signal_units", "dtype", "shape", "name", "channel", "element",
              "atomic_number", "energy_axis_eV", "display_origin", "image_origin"):
        if k in js and not isinstance(js[k], (dict, list)) or (k == "shape" and k in js):
            out[k] = js[k]
    for path, key, val in iter_items(js):
        if key in ("eVperBin", "eV_per_bin", "offset_eV", "numberOfPoints", "pixel_pitch_um",
                   "field_um", "datachannel_units") and not isinstance(val, (dict, list)):
            pk = re.sub(r"_\d+(?=\.|$)", "_N", path)
            if pk not in out and val not in ("", None):
                out[pk] = val
            if len(out) > 25:
                break
    return out


def registration_fields(js):
    """Short scalar fields relevant to registration / overlap / transforms."""
    out = {}
    for path, key, val in iter_items(js):
        if re.search(r"(?i)transform|overlap|anchor|ncc|pearson|landmark|extent|offset_pixels|"
                     r"translation|scale_ratio|correlat|registration|limitation|caveat", path) \
                and not isinstance(val, dict) and "histogram" not in path:
            if isinstance(val, list) and len(val) > 6:
                val = f"list[{len(val)}]"
            out[path] = short(val, 140)
            if len(out) >= 40:
                break
    return out


# --------------------------------------------------------------------------- per-type
def audit_tiff(p):
    with tifffile.TiffFile(p) as tf:
        page = tf.pages[0]
        info = {"shape": list(tf.series[0].shape), "dtype": str(tf.series[0].dtype),
                "n_pages": len(tf.pages)}
        arr = tf.asarray()
    a = np.asarray(arr)
    if a.dtype.kind in "fiu" and a.size:
        sub = a.ravel()[:: max(1, a.size // 200_000)].astype(np.float64)
        finite = np.isfinite(sub)
        info["nan_frac"] = round(float(np.mean(~np.isfinite(a))), 4) if a.dtype.kind == "f" else 0.0
        if finite.any():
            f = sub[finite]
            info["p01_p99"] = [float(f"{np.percentile(f, 1):.4g}"), float(f"{np.percentile(f, 99):.4g}")]
            info["min_max"] = [float(f"{f.min():.4g}"), float(f"{f.max():.4g}")]
    del page
    return info


def audit_npy(p):
    a = np.load(p, mmap_mode="r", allow_pickle=False)
    info = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if a.size <= 5_000_000 and a.dtype.kind in "fiub":
        f = np.asarray(a, dtype=np.float64)
        fin = np.isfinite(f)
        info["nan_frac"] = round(float(1 - fin.mean()), 4)
        if fin.any():
            info["min_max"] = [float(f"{f[fin].min():.4g}"), float(f"{f[fin].max():.4g}")]
    return info


def audit_npz(p):
    members = {}
    with zipfile.ZipFile(p) as zf:
        for zi in zf.infolist():
            if not zi.filename.endswith(".npy"):
                continue
            with zf.open(zi) as fh:
                ver = np.lib.format.read_magic(fh)
                if ver == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
                else:
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
            members[zi.filename[:-4]] = {"shape": list(shape), "dtype": str(dtype),
                                         "uncompressed_MB": round(zi.file_size / 1e6, 1)}
    return {"members": members}


def audit_image(p):
    with Image.open(p) as im:
        return {"size_wh": list(im.size), "mode": im.mode}


def audit_csv(p):
    with open(p, newline="") as fh:
        r = csv.reader(fh)
        header = next(r, [])
        n = sum(1 for _ in r)
    return {"header": header[:12], "n_rows": n}


def audit_json(p):
    js = json.loads(Path(p).read_text())
    geoms = extract_geometry(js)
    info = {
        "n_leaf_values": count_leaves(js),
        "top_level_keys": list(js.keys()) if isinstance(js, dict) else f"<{type(js).__name__}>",
        "units_and_axes": json_units(js),
        "geometry_primary": primary_geometry(geoms),
        "geometry_all": geoms,
    }
    reg = registration_fields(js)
    if reg:
        info["registration_fields"] = reg
    return info


HANDLERS = {".tif": audit_tiff, ".tiff": audit_tiff, ".npy": audit_npy, ".npz": audit_npz,
            ".png": audit_image, ".webp": audit_image, ".jpg": audit_image,
            ".csv": audit_csv, ".json": audit_json}


# --------------------------------------------------------------------------- main
def describe(rec):
    i, s = rec.get("info", {}), rec["suffix"]
    if "error" in rec:
        return f"ERROR {rec['error']}"
    if s in (".tif", ".tiff"):
        return (f"{i['dtype']:8s} {str(tuple(i['shape'])):18s} nan={i.get('nan_frac', 0):<6} "
                f"p1-p99={i.get('p01_p99')}")
    if s == ".npy":
        return f"{i['dtype']:8s} {str(tuple(i['shape'])):18s}" + (
            f" nan={i['nan_frac']} range={i.get('min_max')}" if "nan_frac" in i else "")
    if s == ".npz":
        return "; ".join(f"{k}:{v['dtype']}{tuple(v['shape'])}" for k, v in i["members"].items())
    if s in (".png", ".webp", ".jpg"):
        return f"image {i['size_wh'][0]}x{i['size_wh'][1]} {i['mode']}"
    if s == ".csv":
        return f"{i['n_rows']} rows, header={i['header']}"
    if s == ".json":
        g = fmt_geom(i["geometry_primary"])
        u = i["units_and_axes"].get("units") or i["units_and_axes"].get("signal_units")
        return (f"{i['n_leaf_values']} values; units={short(u, 60)!s}" + (f"\n{'':6s}geom: {g}" if g else "")
                + ("" if i["geometry_primary"] or not i["geometry_all"]
                   else f"\n{'':6s}{len(i['geometry_all'])} regions: "
                   + ", ".join(str(x.get('regionName') or x.get('region_name') or x['path'])
                               for x in i["geometry_all"][:6])))
    return ""


def main(root: Path):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report, lines = {"data_root": str(root), "samples": {}}, []

    def emit(s=""):
        print(s)
        lines.append(s)

    for sample, folder in SAMPLES.items():
        base = root / folder
        if not base.exists():
            emit(f"!! missing sample folder {base}")
            continue
        files = sorted(p for p in base.rglob("*") if p.is_file()
                       and p.suffix.lower() not in SKIP_SUFFIXES and p.name not in SKIP_NAMES)
        skipped = sorted(str(p.relative_to(base)) for p in base.rglob("*.fsexp"))
        emit("=" * 100)
        emit(f"SAMPLE: {sample}   ({folder})   files={len(files)}   skipped .fsexp={skipped}")
        emit("=" * 100)
        recs, cur_dir = [], None
        for p in files:
            rel = p.relative_to(base)
            rec = {"path": str(rel), "suffix": p.suffix.lower(), "bytes": p.stat().st_size}
            h = HANDLERS.get(rec["suffix"])
            if h:
                try:
                    rec["info"] = h(p)
                except Exception as e:  # keep auditing even if one file is odd
                    rec["error"] = f"{type(e).__name__}: {e}"
            recs.append(rec)
            if rel.parent != cur_dir:
                cur_dir = rel.parent
                emit(f"\n  [{cur_dir}]")
            emit(f"    {rel.name:62s} {rec['bytes'] / 1e6:8.2f} MB  {describe(rec)}")
        report["samples"][sample] = {"folder": folder, "files": recs, "skipped_fsexp": skipped}
        emit()

    # Cross-sample geometry table (image channels with a primary region)
    emit("=" * 100)
    emit("GEOMETRY TABLE  (sidecar of each TIFF/NPY channel -> physical field, um)")
    emit("=" * 100)
    for sample, srec in report["samples"].items():
        by_path = {r["path"]: r for r in srec["files"]}
        for r in srec["files"]:
            if r["suffix"] not in (".tif", ".npy") or "info" not in r:
                continue
            side = by_path.get(str(Path(r["path"]).with_suffix(".json")))
            g = side and side.get("info", {}).get("geometry_primary")
            if not g:
                continue
            shp = r["info"]["shape"]
            if "x0_um" in g:
                x0, y0, w, h, un = g["x0_um"], g["y0_um"], g["w_um"], g["h_um"], "um"
            else:
                x0, y0, w, h, un = (g["regionXOrigin"], g["regionYOrigin"], g["regionWidth"],
                                    g["regionHeight"], g["regionUnits"])
            try:
                px = f"{float(w) / shp[-1]:.4f}x{float(h) / shp[-2]:.4f}"
            except Exception:
                px = "?"
            emit(f"  {sample:20s} {r['path'][-58:]:58s} {str(tuple(shp)):14s} "
                 f"x0={x0!s:>10.10} y0={y0!s:>10.10} w={w!s:>8.8} h={h!s:>8.8} {un:3s} px={px} {un}/px")

    (OUT_DIR / "audit_report.json").write_text(json.dumps(report, indent=1, default=str).replace(str(PROJECT) + "/", ""))
    (OUT_DIR / "audit_summary.md").write_text("```\n" + "\n".join(lines) + "\n```\n")
    print(f"\nwrote {OUT_DIR / 'audit_report.json'} and audit_summary.md")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT)
