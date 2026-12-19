"""Is there a rotation or a scale between the AFM map and the SEM frame, beyond the shift?

For every field with BSD quadrants the AFM map is placed as in ``build_stacks.py`` (brass: the
package's feature-aligned map; polymer: the stored scan coordinates; each with the shift found
before), then turned and magnified about the centre of its field and shifted again; every
combination is scored by how much of the four quadrant shares the AFM slopes explain. The value
at rotation 0 and scale 1 is the translation-only score. Searched separately: trace, retrace,
and the left and right halves of the trace field (coarse grid only). The grids and what counts
as "found" were fixed before the first run.

Not used for the choice, reported afterwards: the saved BSD height against AFM with the shift
alone and with the best transform.

Run:  PYTHONPATH=src python scripts/register_similarity.py data/raw [--fields brass] [--jobs 8] [--out outputs/register_similarity.json]
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tifffile
from build_stacks import AFM_RETRACE_SHIFT, AFM_SHIFT
from register_fields import FIELDS, extent

from corrscope import provenance, register

ANGLES = [round(-5 + 0.5 * i, 1) for i in range(21)]     # degrees
SCALES = [round(0.90 + 0.01 * i, 2) for i in range(21)]
FINE_ANGLE, FINE_SCALE = [round(0.1 * i, 1) for i in range(-5, 6)], [round(0.002 * i, 3) for i in range(-5, 6)]
MAX_SHIFT = 6  # bins of 4 SEM pixels around the known shift


def load(name: str, raw: Path) -> tuple[dict, np.ndarray, dict[str, np.ndarray]]:
    """Quadrants, saved BSD height, and the AFM maps on the SEM grid with the known shift applied."""
    spec = FIELDS[name]
    folder = next(iter(sorted(raw.glob(spec["dir"]))))
    quad = {q.upper(): tifffile.imread(folder / spec["quadrants"].format(q=q)).astype(float) for q in spec["q"]}
    sem_extent = extent((folder / spec["quadrants"].format(q=spec["q"][0])).with_suffix(".json"))
    saved = tifffile.imread(folder / spec["saved_height"]).astype(float)
    maps = {}
    for key, afm_file, shift in zip(("trace", "retrace"), spec["afm"], (AFM_SHIFT[name], AFM_RETRACE_SHIFT[name]), strict=True):
        if name == "brass":
            placed = np.load(folder / f"{Path(afm_file).stem}_feature_aligned_to_sem.npy").astype(float)
        else:
            placed = register.place(tifffile.imread(folder / afm_file).astype(float), extent((folder / afm_file).with_suffix(".json")),
                                    saved.shape, sem_extent)
        maps[key] = register.shift_map(placed, *shift)
    return quad, saved, maps


def search(task: tuple[str, str, Path]) -> tuple[str, str, dict]:
    name, part, raw = task
    quad, saved, maps = load(name, raw)
    afm = maps["retrace" if part == "retrace" else "trace"]
    rr, cc = np.nonzero(np.isfinite(afm))
    centre = (float(rr.mean()), float(cc.mean()))  # the same centre for the whole field and its halves
    overlap = 0.6
    if part in ("left_half", "right_half"):
        mid = int(round(centre[1]))
        half = np.full(afm.shape, np.nan)
        sl = slice(0, mid) if part == "left_half" else slice(mid, None)
        half[:, sl] = afm[:, sl]
        afm, overlap = half, 0.5
    coarse = register.slope_similarity_search(afm, quad, ANGLES, SCALES, centre=centre, max_shift=MAX_SHIFT, min_overlap=overlap)
    grid = coarse.pop("r2_grid")
    i0, j0 = ANGLES.index(0.0), SCALES.index(1.0)
    row = {"pixels_afm_on_sem_grid": int(np.isfinite(afm).sum()), "centre_row_col": [round(c, 1) for c in centre], "coarse": coarse,
           "coarse_r2_by_angle_at_scale_1": dict(zip(map(str, ANGLES), np.round(grid[:, j0], 4).tolist(), strict=True)),
           "coarse_r2_by_scale_at_angle_0": dict(zip(map(str, SCALES), np.round(grid[i0], 4).tolist(), strict=True)),
           "coarse_grid_r2_min_median_max": [round(float(v), 4) for v in (np.nanmin(grid), np.nanmedian(grid), np.nanmax(grid))]}
    if part in ("trace", "retrace"):
        angles = [round(coarse["best_angle_deg"] + d, 1) for d in FINE_ANGLE]
        scales = [round(coarse["best_scale"] + d, 3) for d in FINE_SCALE]
        fine = register.slope_similarity_search(afm, quad, angles, scales, centre=centre, max_shift=MAX_SHIFT, min_overlap=overlap)
        fine.pop("r2_grid")
        row["fine"] = fine
        best = register.shift_map(register.similarity(afm, fine["best_angle_deg"], fine["best_scale"], centre), *fine["best_shift_dy_dx_px"])
        plain = register.shift_map(afm, *coarse["shift_translation_only_dy_dx_px"])
        row["saved_height_vs_afm_shift_only"] = register.height_agreement(saved, plain)
        row["saved_height_vs_afm_best_transform"] = register.height_agreement(saved, best)
    return name, part, row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("--fields", nargs="*", default=list(FIELDS))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("outputs/register_similarity.json"))
    args = parser.parse_args()
    tasks = [(name, part, args.raw) for name in args.fields for part in ("trace", "retrace", "left_half", "right_half")]
    result: dict = {"angles_deg": ANGLES, "scales": SCALES, "fine_offsets_deg": FINE_ANGLE, "fine_offsets_scale": FINE_SCALE,
                    "shift_window_sem_px": 4 * MAX_SHIFT, "shift_step_sem_px": 4, "fields": {name: {} for name in args.fields}}
    with Pool(min(args.jobs, len(tasks))) as pool:
        for name, part, row in pool.imap_unordered(search, tasks):
            result["fields"][name][part] = row
            print(name, part, json.dumps({k: v for k, v in row.items() if not k.startswith("coarse_r2_by")}), flush=True)
    result["provenance"] = provenance.collect({"script": "scripts/register_similarity.py", "fields": args.fields})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
