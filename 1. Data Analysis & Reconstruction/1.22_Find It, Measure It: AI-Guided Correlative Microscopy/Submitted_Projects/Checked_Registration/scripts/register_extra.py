"""Registration checks beyond the BSD slope fit of ``register_fields.py``.

1. Wire: is the EDS frame on the SE frame? Is the AFM where and as large as its sidecar says?
   (There are no BSD quadrants on the wire, so the link used is: polishing relief follows the
   phases, hence AFM height against the Cu map, and independently against the SE image.)
2. Brass: is the EDS field on the SEM frame (Zn share of the cube against the BSD sum and SE)?
3. Polymer fine area: are the SE images on the BSD frame? Is the FIRE scan on the AFM scan, and
   do trace and retrace agree (FIRE topography and AFM topography, each against the other)?
4. All BSD fields: does the slope fit give the same shift on each half of the AFM field?

Run:  PYTHONPATH=src python scripts/register_extra.py data/raw [--out outputs/register_extra.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from register_fields import FIELDS, extent
from scipy import ndimage
from skimage.feature import match_template

from corrscope import register

BRASS_EXTRA_SHIFT = (-28, 84)  # brass_slope_fit.py: on top of the package's feature-aligned map


def read(path: Path) -> np.ndarray:
    return tifffile.imread(path).astype(float)


def strip(search: dict) -> dict:
    return {k: v for k, v in search.items() if k != "r2_map"}


def template_peak(image: np.ndarray, template: np.ndarray, sign: int) -> dict:
    """Best normalised cross-correlation of ``template`` anywhere in ``image`` and the best one elsewhere."""
    ncc = sign * match_template(image, template, pad_input=True, mode="constant", constant_values=float(image.mean()))
    iy, ix = np.unravel_index(ncc.argmax(), ncc.shape)
    other = ncc.copy()
    other[max(0, iy - 15): iy + 16, max(0, ix - 15): ix + 16] = -1
    return {"ncc": round(float(ncc.max()), 3), "next_best_elsewhere": round(float(other.max()), 3),
            "centre_row_col_px": [int(iy), int(ix)]}


def wire(raw: Path) -> dict:
    folder = next(iter(sorted(raw.glob("*Wire*/*/data/Superconducting_Wire/AFM_SEM_EDS"))))
    se = register.bin_mean(read(folder / "se_60um_4000px.tif"), 4)  # 1000 px, 60 nm, as the EDS maps
    eds = {e: read(folder / f"eds_{e}_60um_1000px.tif") for e in ("Cu", "Nb", "Sn", "Ta")}
    out: dict = {"pixel_um": 0.06}
    # EDS against SE: shifts of +-60 px in steps of 2 px (bins of 2)
    search = register.regression_shift_search([register.bin_mean(v, 2) for v in eds.values()], [register.bin_mean(se, 2)], max_shift=30)
    search["best_shift_dy_dx_um"] = [round(s * 0.12, 2) for s in search["best_shift_dy_dx"]]
    out["eds_to_se_bins_of_120nm"] = strip(search)
    # AFM: assume a true scan width, resample to 60 nm pixels, look for it anywhere in the 60 um field
    afm = {n: read(folder / n) for n in ("afm_topography_retrace_60um_500px.tif", "afm_topography_retrace_20um_500px.tif")}
    a, b = afm.values()
    out["afm_60um_file_vs_20um_file_pixel_for_pixel_r"] = round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 4)
    best = register.regression_shift_search([a], [b], max_shift=15)
    out["afm_60um_file_vs_20um_file_best_shift_px"] = strip(best)
    for name, z in afm.items():
        rows = {}
        for width in (16, 18, 19, 19.5, 20, 20.5, 21, 22, 24, 30, 40, 60):
            n = int(round(width / 0.06))
            small = ndimage.zoom(ndimage.gaussian_filter(z, max(0.01, 0.4 * 500 / n)), n / 500, order=1)
            if n > 660:  # too large to slide: use the central 40 um of the template
                c = (n - 660) // 2
                small = small[c: c + 660, c: c + 660]
            rows[str(width)] = {"Cu_negative": template_peak(eds["Cu"], small, -1), "Nb_positive": template_peak(eds["Nb"], small, 1),
                                "SE_positive": template_peak(se, small, 1)}
        out[name] = {"sidecar_scan_width_um": json.loads((folder / name).with_suffix(".json").read_text())["scan_width_um"],
                     "by_assumed_width_um": rows}
    return out


def brass_eds(raw: Path) -> dict:
    """Where is the SEM frame inside the (larger) EDS field? The SEM image, blurred to the EDS
    resolution, is looked for anywhere in the EDS maps upsampled 4x (0.111 um, about 4 SEM pixels)."""
    base = next(iter(sorted(raw.glob("*Brass*/*/data/Brass"))))
    cube = np.load(base / "EDS/eds_spectral_cube_counts.npy")
    energy = np.load(base / "EDS/eds_spectral_energy_eV.npy")
    zn = cube[:, :, np.abs(energy - 8637) <= 100].sum(axis=2)
    eds_extent = extent(base / "EDS/eds_Cu_element_map.json")
    sem_extent = extent(base / "SEM_BSD_AFM/bsd_NE.json")
    quad = [read(base / f"SEM_BSD_AFM/bsd_{q}.tif") for q in ("NE", "NW", "SE", "SW")]
    bsd_sum = np.nan_to_num(sum(quad), nan=float(np.nanmedian(sum(quad))))
    sem = {"bsd_sum": bsd_sum, "se": read(base / "SEM_BSD_AFM/sem_secondary_electron.tif")}
    up = 4
    per_um = cube.shape[1] * up / (eds_extent["xEnd"] - eds_extent["xStart"])
    nominal = [(sem_extent["yStart"] - eds_extent["yStart"]) * per_um, (sem_extent["xStart"] - eds_extent["xStart"]) * per_um]
    sem_px_per_up = (eds_extent["xEnd"] - eds_extent["xStart"]) / (cube.shape[1] * up) / ((sem_extent["xEnd"] - sem_extent["xStart"]) / 1000)
    out: dict = {"upsampled_eds_pixel_um": round(1 / per_um, 4), "sem_frame_corner_from_stored_coordinates_px": [round(v, 1) for v in nominal]}
    crop = 10
    for eds_name, eds_map in (("eds_total_counts", cube.sum(axis=2)), ("eds_zn_counts", zn)):
        image = ndimage.zoom(eds_map, up, order=1)
        for sem_name, sem_map in sem.items():
            template = ndimage.gaussian_filter(register.bin_mean(sem_map, 4), 2.0)[crop:-crop, crop:-crop]
            ncc = match_template(image, template)
            iy, ix = np.unravel_index(ncc.argmax(), ncc.shape)
            other = ncc.copy()
            other[max(0, iy - 10): iy + 11, max(0, ix - 10): ix + 11] = -1
            corner = [int(iy) - crop, int(ix) - crop]
            at_nominal = ncc[int(round(nominal[0])) + crop, int(round(nominal[1])) + crop]
            out[f"{eds_name}_vs_{sem_name}"] = {
                "ncc": round(float(ncc.max()), 3), "next_best_elsewhere": round(float(other.max()), 3),
                "ncc_at_stored_coordinates": round(float(at_nominal), 3), "sem_frame_corner_found_px": corner,
                "eds_shift_dy_dx_sem_px": [round((nominal[0] - corner[0]) * sem_px_per_up), round((nominal[1] - corner[1]) * sem_px_per_up)]}
    return out


def polymer_fine(raw: Path) -> dict:
    """Fine area: SE images against the BSD frame, and how well the scanning-probe maps repeat."""
    folder = next(iter(sorted(raw.glob("*Polymer*/*/data/Polymer/fine_area/SEM_BSD_AFM"))))
    quad = sum(read(folder / f"bsd_{q}.tif") for q in ("ne", "nw", "se", "sw"))
    bsd_sum = register.bin_mean(np.nan_to_num(quad, nan=float(np.nanmedian(quad))), 2)
    se = {kv: register.bin_mean(read(folder / f"sem_se_{kv}.tif"), 2) for kv in ("7p5kV", "15kV")}
    out = {"se_7p5kV_to_bsd_sum_bins_of_2px": strip(register.regression_shift_search([se["7p5kV"]], [bsd_sum], max_shift=20)),
           "se_15kV_to_bsd_sum_bins_of_2px": strip(register.regression_shift_search([se["15kV"]], [bsd_sum], max_shift=20)),
           "se_15kV_to_se_7p5kV_bins_of_2px": strip(register.regression_shift_search([se["15kV"]], [se["7p5kV"]], max_shift=20))}
    full = read(folder / "sem_se_15kV.tif")
    out["se_15kV_correlation_of_neighbouring_pixels"] = round(float(np.corrcoef(full[:, :-1].ravel(), full[:, 1:].ravel())[0, 1]), 3)
    full = read(folder / "sem_se_7p5kV.tif")
    out["se_7p5kV_correlation_of_neighbouring_pixels"] = round(float(np.corrcoef(full[:, :-1].ravel(), full[:, 1:].ravel())[0, 1]), 3)
    pairs = {"afm_trace_to_afm_retrace": ("afm_topography_trace_processed", "afm_topography_retrace_processed"),
             "fire_topography_trace_to_retrace": ("fire_topography_trace_processed", "fire_topography_retrace_processed"),
             "fire_topography_to_afm_trace": ("fire_topography_trace_processed", "afm_topography_trace_processed"),
             "fire_topography_to_afm_retrace": ("fire_topography_retrace_processed", "afm_topography_retrace_processed")}
    for name, (a, b) in pairs.items():
        za, zb = read(folder / f"{a}.tif"), read(folder / f"{b}.tif")
        row = strip(register.regression_shift_search([za], [zb], max_shift=20))
        row["pearson_r_at_zero_shift"] = round(float(np.corrcoef(za.ravel(), zb.ravel())[0, 1]), 3)
        out[f"{name}_px_of_44nm"] = row
    return out


def halves(raw: Path) -> dict:
    out = {}
    for name, spec in FIELDS.items():
        folder = next(iter(sorted(raw.glob(spec["dir"]))))
        quad = {q.upper(): read(folder / spec["quadrants"].format(q=q)) for q in spec["q"]}
        if name == "brass":  # from the package's aligned map: the stored coordinates are too far off
            placed = np.load(folder / "afm_height_trace_processed_feature_aligned_to_sem.npy").astype(float)
        else:
            sem_extent = extent((folder / spec["quadrants"].format(q=spec["q"][0])).with_suffix(".json"))
            placed = register.place(read(folder / spec["afm"][0]), extent((folder / spec["afm"][0]).with_suffix(".json")), (1000, 1000), sem_extent)
        cols = np.nonzero(np.isfinite(placed).any(axis=0))[0]
        mid = int((cols.min() + cols.max()) // 2)
        rows = {}
        for part, sl in (("whole", slice(None)), ("left_half", slice(0, mid)), ("right_half", slice(mid, None))):
            half = np.full(placed.shape, np.nan)
            half[:, sl] = placed[:, sl]
            s = register.slope_shift_search(half, quad, step=4, max_shift=32, min_overlap=0.5)
            rows[part] = {k: s[k] for k in ("best_shift_dy_dx_px", "r2_at_best", "highest_r2_elsewhere")}
        out[name] = rows
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/register_extra.json"))
    parser.add_argument("--only", nargs="*", default=["wire", "brass_eds", "polymer_fine", "halves"])
    args = parser.parse_args()
    steps = {"wire": wire, "brass_eds": brass_eds, "polymer_fine": polymer_fine, "halves": halves}
    result = json.loads(args.out.read_text()) if args.out.exists() else {}
    for name in args.only:
        result[name] = steps[name](args.raw)
        print(name, json.dumps(result[name], indent=1), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
