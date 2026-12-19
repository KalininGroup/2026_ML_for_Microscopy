"""Data loading for the three FusionScope hackathon packages.

Every image is returned together with a :class:`Frame` that records its
physical extent (µm, stage coordinates as saved by the instrument) so that
modalities can be placed on a common grid.  Stage coordinates are only a
*nominal* registration: the brass and wire analyses show they can be off by
several µm, so every pipeline refines them (see ``registration.py``).

Set the environment variable ``FS122_DATA`` to the folder that holds the
extracted ``brass/``, ``polymer/`` and ``wire/`` packages (default
``data/ in the repository``; run ``scripts/extract_data.py`` to create it from the zips).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

DATA_ROOT = Path(os.environ.get("FS122_DATA") or Path(__file__).resolve().parents[1] / "data").expanduser().resolve()


@dataclass
class Frame:
    """Physical placement of a raster.

    x0/y0 is the stage position of the first column/row centre and x1/y1 of
    the last column/row centre (FusionScope convention, display origin UL).
    """

    x0: float
    x1: float
    y0: float
    y1: float
    shape: tuple  # (rows, cols)
    name: str = ""

    @property
    def px(self) -> float:  # µm per column
        return (self.x1 - self.x0) / (self.shape[1] - 1)

    @property
    def py(self) -> float:  # µm per row
        return (self.y1 - self.y0) / (self.shape[0] - 1)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    def to_pix(self, x, y):
        return (np.asarray(x) - self.x0) / self.px, (np.asarray(y) - self.y0) / self.py

    def to_world(self, c, r):
        return self.x0 + np.asarray(c) * self.px, self.y0 + np.asarray(r) * self.py

    @classmethod
    def from_region(cls, origin_x, origin_y, width, height, shape, name=""):
        return cls(origin_x, origin_x + width, origin_y, origin_y + height, tuple(shape), name)


def read(path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path)
    return tifffile.imread(path)


def read_json(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _frame_info(meta: dict) -> dict:
    fa = meta.get("frame_attributes", {})
    return fa.get("FRAME_INFO", meta.get("frame_info", {}))


# --------------------------------------------------------------------- brass
def load_brass(root: Path | None = None) -> dict:
    root = Path(root or DATA_ROOT) / "brass" / "data" / "Brass"
    S = root / "SEM_BSD_AFM"
    E = root / "EDS"
    d: dict = {"root": root, "name": "brass"}
    se_meta = read_json(S / "sem_secondary_electron.json")
    fi = _frame_info(se_meta)
    d["sem_frame"] = Frame(fi["xStart"], fi["xEnd"], fi["yStart"], fi["yEnd"], (1000, 1000), "SEM/BSD")
    d["se"] = read(S / "sem_secondary_electron.tif").astype(np.float64)
    d["bsd"] = {q: read(S / f"bsd_{q}.tif").astype(np.float64) for q in ("NE", "NW", "SE", "SW")}
    d["bsd_composition"] = read(S / "composition_processed.tif").astype(np.float64)
    d["bsd_height_saved"] = read(S / "height_shape_from_shading_processed.tif").astype(np.float64)
    d["survey_se"] = read(root / "optional_survey" / "Survey" / "sem_secondary_electron_survey.tif").astype(np.float64)

    reg = read_json(root / "metadata" / "registration_assessment.json")
    af = reg["afm_frame"]
    d["afm_frame"] = Frame(af["xStart"], af["xEnd"], af["yStart"], af["yEnd"], tuple(af["shape_yx"]), "AFM")
    for k in ("trace", "retrace"):
        d[f"afm_{k}"] = read(S / f"afm_height_{k}_processed.tif").astype(np.float64)  # µm
        d[f"afm_{k}_raw"] = read(S / f"afm_height_{k}_acquired.tif").astype(np.float64)
        d[f"afm_{k}_provided_on_sem"] = read(S / f"afm_height_{k}_processed_feature_aligned_to_sem.npy").astype(np.float64)
    d["provided_registration"] = read_json(root / "metadata" / "cross_modal_registration.json")

    cm = read_json(E / "eds_spectral_cube_metadata.json")
    st = cm["static_metadata"]
    n = st["xCount"]
    # scan box of 40 µm sampled by 90 pixels: pixel centres at start + (i+0.5)*pitch
    pitch = st["scanW"] / n
    d["eds_frame"] = Frame(st["scanXstart"] + pitch / 2, st["scanXstart"] + st["scanW"] - pitch / 2,
                           st["scanYstart"] + pitch / 2, st["scanYstart"] + st["scanH"] - pitch / 2, (n, n), "EDS")
    d["eds_cube"] = np.load(E / "eds_spectral_cube_counts.npy", mmap_mode="r")
    d["eds_energy"] = np.load(E / "eds_spectral_energy_eV.npy")
    d["eds_live_time"] = np.asarray(cm["per_pixel_metadata"]["liveTime"], dtype=float)
    d["eds_point_counts"] = np.load(E / "eds_point_spectrum_counts.npy")
    d["eds_point_energy"] = np.load(E / "eds_point_spectrum_energy_eV.npy")
    pm = read_json(E / "eds_point_spectrum_counts.json")["static_metadata"]
    d["eds_point_xy"] = (pm["scanXstart"] + pm["scanW"] / 2, pm["scanYstart"] + pm["scanH"] / 2)
    d["eds_map_Cu"] = read(E / "eds_Cu_element_map.tif").astype(np.float64)
    d["eds_map_Zn"] = read(E / "eds_Zn_element_map.tif").astype(np.float64)
    d["eds_Cu_on_sem_provided"] = np.load(E / "eds_Cu_map_on_sem_grid.npy").astype(np.float64)
    return d


# ------------------------------------------------------------------- polymer
def load_polymer(root: Path | None = None) -> dict:
    root = Path(root or DATA_ROOT) / "polymer" / "data" / "Polymer"
    F = root / "fine_area" / "SEM_BSD_AFM"
    E = root / "fine_area" / "EDS"
    Bd = root / "broad_area" / "SEM_BSD_AFM"
    reg = read_json(root / "metadata" / "registration_and_limitations.json")
    mf = reg["main_field"]

    def fr(r, shape, name):
        return Frame.from_region(r["regionXOrigin"], r["regionYOrigin"], r["regionWidth"], r["regionHeight"], shape, name)

    d: dict = {"root": root, "name": "polymer", "registration_meta": reg}
    fine = {
        "sem_frame": fr(mf["sem_region"], (1000, 1000), "SEM/BSD fine"),
        "afm_frame": fr(mf["afm_region"], (500, 500), "AFM fine"),
        "fire_frame": fr(mf["fire_region"], (500, 500), "FIRE fine"),
        "eds_frame": fr(mf["eds_region"], (90, 90), "EDS fine"),
        "se_7p5kV": read(F / "sem_se_7p5kV.tif").astype(float),
        "se_15kV": read(F / "sem_se_15kV.tif").astype(float),
        "bsd": {q.upper(): read(F / f"bsd_{q}.tif").astype(float) for q in ("ne", "nw", "se", "sw")},
        "bsd_composition": read(F / "bsd_composition.tif").astype(float),
        "bsd_height_saved": read(F / "bsd_height_shape_from_shading.tif").astype(float),
    }
    for k in ("trace", "retrace"):
        fine[f"afm_{k}"] = read(F / f"afm_topography_{k}_processed.tif").astype(float)
        fine[f"fire_topo_{k}"] = read(F / f"fire_topography_{k}_processed.tif").astype(float)
        fine[f"fire_stiffness_{k}"] = read(F / f"fire_stiffness_{k}.tif").astype(float)
        fine[f"fire_adhesion_{k}"] = read(F / f"fire_adhesion_{k}.tif").astype(float)
        fine[f"fire_error_{k}"] = read(F / f"fire_error_{k}.tif").astype(float)
    fine["eds_cube"] = np.load(E / "eds_spectral_cube_counts.npy", mmap_mode="r")
    fine["eds_energy"] = np.load(E / "eds_spectral_energy_eV.npy")
    fine["eds_live_time"] = np.load(E / "eds_liveTime.npy")
    d["fine"] = fine

    ba = reg["broad_area_assessment"]
    broad = {
        "sem_frame": fr(ba["sem_bsd_region"], (1000, 1000), "SEM/BSD broad"),
        "afm_frame": fr(ba["afm_fire_region"], (500, 500), "AFM broad"),
        "se": read(Bd / "sem_se_broad.tif").astype(float),
        "bsd": {q.upper(): read(Bd / f"bsd_{q}_broad.tif").astype(float) for q in ("ne", "nw", "se", "sw")},
        "bsd_composition": read(Bd / "bsd_composition_broad.tif").astype(float),
        "bsd_height_saved": read(Bd / "bsd_height_broad.tif").astype(float),
    }
    for k in ("trace", "retrace"):
        broad[f"afm_{k}"] = read(Bd / f"afm_topography_{k}.tif").astype(float)
        broad[f"fire_stiffness_{k}"] = read(Bd / f"fire_stiffness_{k}.tif").astype(float)
        broad[f"fire_adhesion_{k}"] = read(Bd / f"fire_adhesion_{k}.tif").astype(float)
    d["broad"] = broad
    return d


# ---------------------------------------------------------------------- wire
def load_wire(root: Path | None = None) -> dict:
    root = Path(root or DATA_ROOT) / "wire" / "data" / "Superconducting_Wire"
    A = root / "AFM_SEM_EDS"
    meta = read_json(root / "metadata" / "dataset_metadata.json")
    chans = {c["file"]: c for c in meta["channels"]}

    def fr(fname):
        c = chans[fname]
        a = read(A / fname)
        return Frame.from_region(c["region_origin_x_um"], c["region_origin_y_um"], c["scan_width_um"],
                                 c["scan_height_um"], a.shape, fname)

    d: dict = {"root": root, "name": "wire", "meta": meta}
    d["se60"] = read(A / "se_60um_4000px.tif").astype(float)
    d["se60_frame"] = fr("se_60um_4000px.tif")
    d["eds60"] = {el: read(A / f"eds_{el}_60um_1000px.tif").astype(float) for el in ("Cu", "Nb", "Sn", "Ta")}
    d["eds60_frame"] = fr("eds_Cu_60um_1000px.tif")
    d["afm60_labelled"] = read(A / "afm_topography_retrace_60um_500px.tif").astype(float)
    d["afm60_frame_nominal"] = fr("afm_topography_retrace_60um_500px.tif")
    d["afm20"] = read(A / "afm_topography_retrace_20um_500px.tif").astype(float)
    d["afm20_phase"] = read(A / "afm_phase_retrace_20um_500px.tif").astype(float)
    d["afm20_frame_nominal"] = fr("afm_topography_retrace_20um_500px.tif")
    d["se700"] = read(A / "se_700um_1000px.tif").astype(float)
    d["se700_frame"] = fr("se_700um_1000px.tif")
    d["eds700"] = {el: read(A / f"eds_{el}_700um_1000px.tif").astype(float)
                   for el in ("C", "N", "O", "Al", "Si", "Cu", "Nb", "Sn")}
    return d
