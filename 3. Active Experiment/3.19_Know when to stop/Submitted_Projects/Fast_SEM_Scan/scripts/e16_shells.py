"""E16 (post hoc): paint a lighter shell inside the labelled carbide of BSE training patches.

Choices fixed before the run: logs/e16_choices_before_run.md. Used by scripts/e16_train.py.
src/ours is imported, never edited.

Per sample index:
- ours.augment.PatchSource.params(idx) is unchanged, so region, view, crop, window, flips, rotation,
  gamma, contrast, brightness, blur and noise are those of the primary models, sample for sample.
- The painting has its own generator, numpy default_rng([seed, idx, 16]). Draws, in this order:
  paint (p 0.5), f ~ U(0.20, 0.99), t ~ U(0.30, 0.95), then (only if painted) the field grid.
- Only BSE views (fast and slow) are painted. An unpainted sample is PatchSource.sample(idx) itself.
- A painted sample: the 1024 normalisation window is painted first; the unchanged PatchSource code then
  takes the z-score statistics and the crop from the painted window. Labels and targets never change.

Shell: carbide = the region's binary label (the ignore band is painted too). depth = Euclidean distance
to the nearest background pixel of the full-frame label (image borders are not edges). ratio = depth /
field, field = uniform values on a grid with nodes about every 128 px, bicubic, clipped to [0.2, 1.8].
Shell = carbide pixels whose ratio is at or below the f-quantile over the window's carbide. Brightness:
+ t x (matrix median - carbide median) of the window (medians of the 9 x 9-eroded matrix and carbide, as
in the diagnosis), a constant, so the noise stays; the core-to-shell edge ramps over about 1 px; nothing
outside the label changes. If the matrix is not brighter than the carbide, nothing is painted.

    .venv/Scripts/python.exe -I scripts/e16_shells.py --preview     # results/e16_shells/preview.png
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from ours.augment import PatchSource  # noqa: E402  (imported, not copied)
from ours.common import LeakageError, training_target  # noqa: E402

RNG_TAG = 16
SHELL = {
    "views": ["bse_low", "bse_high"],
    "p": 0.5,
    "f_min": 0.20,
    "f_max": 0.99,
    "t_min": 0.30,
    "t_max": 0.95,
    "field_min": 0.2,
    "field_max": 1.8,
    "field_spacing_px": 128,
    "field": "uniform values on a grid with nodes about every 128 px over the window, bicubic, clipped to [0.2, 1.8]",
    "depth": "Euclidean distance to the nearest background pixel of the full-frame binary label; image borders are not edges",
    "shell": "carbide pixels with depth / field at or below the f-quantile over the window's carbide",
    "brightness": "+ t x (matrix median - carbide median) of the window; medians over the 9 x 9 ellipse-eroded "
                  "matrix and carbide; nothing painted if the matrix is not brighter",
    "erode_px": 9,
    "transition_px": 1.0,
    "rng": "numpy default_rng([seed, sample index, 16]); draws: paint, f, t, then the field grid",
    "choices": "logs/e16_choices_before_run.md",
}


def describe(shell: dict = SHELL) -> str:
    return (f"BSE only, p {shell['p']}, f {shell['f_min']:.2f}-{shell['f_max']:.2f}, "
            f"t {shell['t_min']:.2f}-{shell['t_max']:.2f}")


# ------------------------------------------------------------------ painting


def median_u8(values: np.ndarray) -> float:
    """np.median of uint8 values, from a histogram (faster on large windows)."""
    n = int(values.size)
    c = np.cumsum(np.bincount(values.ravel(), minlength=256))
    lo = int(np.searchsorted(c, (n - 1) // 2, side="right"))
    hi = int(np.searchsorted(c, n // 2, side="right"))
    return (lo + hi) / 2.0


def grid_shape(h: int, w: int, spacing: int) -> tuple[int, int]:
    return max(2, math.ceil(h / spacing) + 1), max(2, math.ceil(w / spacing) + 1)


def make_field(grid: np.ndarray, h: int, w: int, lo: float, hi: float) -> np.ndarray:
    f = cv2.resize(np.asarray(grid, np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(f, lo, hi)


@dataclass(frozen=True)
class RegionMaps:
    """Full-frame maps of one region, computed once: binary label, depth, eroded carbide and matrix."""
    lab: np.ndarray
    depth: np.ndarray
    core: np.ndarray
    matrix: np.ndarray


def region_maps(label: np.ndarray, erode_px: int = 9) -> RegionMaps:
    lab = np.asarray(label, bool).view()  # own flags: the caller's array stays writable
    depth = ndimage.distance_transform_edt(lab).astype(np.float32)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px))
    core = cv2.erode(lab.astype(np.uint8), se) > 0
    matrix = cv2.erode((~lab).astype(np.uint8), se) > 0
    for a in (lab, depth, core, matrix):
        a.setflags(write=False)
    return RegionMaps(lab, depth, core, matrix)


def paint_window(win: np.ndarray, lab: np.ndarray, depth: np.ndarray, core: np.ndarray, matrix: np.ndarray,
                 f: float, t: float, field: np.ndarray, transition_px: float = 1.0) -> tuple[np.ndarray, dict]:
    """Return (painted copy of the uint8 window, info). The window itself is the result when nothing is
    painted (info['painted'] False). Only pixels inside `lab` can change."""
    info = {"painted": False, "f": float(f), "t": float(t)}
    if win.dtype != np.uint8:
        raise ValueError("expected a uint8 window")
    n = int(lab.sum())
    core_v, matrix_v = win[core], win[matrix]
    if n == 0 or core_v.size == 0 or matrix_v.size == 0:
        info["reason"] = "no carbide or no eroded carbide/matrix in the window"
        return win, info
    c_med, m_med = median_u8(core_v), median_u8(matrix_v)
    info.update(carbide_median=c_med, matrix_median=m_med)
    if m_med <= c_med:
        info["reason"] = "matrix not brighter than carbide"
        return win, info
    delta = float(t) * (m_med - c_med)
    d = depth[lab]
    fl = field[lab]
    ratio = d / fl
    q = float(np.quantile(ratio, f))
    w = np.clip(0.5 + (q * fl - d) / float(transition_px), 0.0, 1.0)  # 1 in the shell, 0 in the core
    out = win.copy()
    out[lab] = np.clip(np.rint(win[lab].astype(np.float32) + w * np.float32(delta)), 0, 255).astype(np.uint8)
    info.update(painted=True, delta=delta, quantile=q, shell_share=float(np.mean(ratio <= q)),
                weight_share=float(w.mean()))
    return out, info


# ------------------------------------------------------------------ labels through the guard


def load_shell_labels(access, rois) -> dict:
    """Binary labels of the training regions, read through the trainer's TrainingAccess (it refuses any
    region outside the fold's training set, so a held-out region is never loaded)."""
    out = {roi: np.asarray(access.label(roi), bool) for roi in rois}
    loaded = {roi for roi, _ in access.loaded}
    if not loaded <= set(access.spec.train_rois):
        raise LeakageError(f"loaded non-training regions: {sorted(loaded - set(access.spec.train_rois))}")
    return out


# ------------------------------------------------------------------ patch source


class _Window(PatchSource):
    """The unchanged PatchSource.sample over one (painted) window: the parent's params for this index,
    shifted into window coordinates. Built per sample, so no state is shared between threads."""

    def __init__(self, parent: PatchSource, p: dict, window: np.ndarray):
        wt, wl, wh, ww = p["win"]
        self.images = {(p["roi"], p["view"]): window}
        self.targets = {p["roi"]: parent.targets[p["roi"]][wt : wt + wh, wl : wl + ww]}
        self.rois, self.s, self.seed = parent.rois, parent.s, parent.seed
        self.augment_intensity = parent.augment_intensity
        self.image_interp, self.target_interp = parent.image_interp, parent.target_interp
        self._p = {**p, "top": p["top"] - wt, "left": p["left"] - wl, "win": (0, 0, wh, ww)}

    def params(self, idx: int) -> dict:
        return self._p


class ShellPatchSource(PatchSource):
    """PatchSource whose BSE samples get a painted shell with probability p (own generator per index)."""

    def __init__(self, images, targets, rois, settings, seed, *, labels: dict, shell: dict = SHELL, **kw):
        super().__init__(images, targets, rois, settings, seed, **kw)
        self.shell = dict(shell)
        if set(labels) != set(self.rois):
            raise LeakageError(f"labels given for {sorted(labels)}, training regions {sorted(self.rois)}")
        self.maps = {}
        for roi in self.rois:
            lab = np.asarray(labels[roi], bool)
            if not np.array_equal(training_target(lab, self.s["band_radius_px"]), targets[roi]):
                raise ValueError(f"{roi}: the binary label does not give the training target")
            self.maps[roi] = region_maps(lab, int(self.shell["erode_px"]))

    def decide(self, idx: int, p: dict | None = None) -> dict | None:
        """The painting draw for sample idx (None: not painted). Uses only default_rng([seed, idx, 16])."""
        sh = self.shell
        g = np.random.default_rng([self.seed, int(idx), RNG_TAG])
        paint = bool(g.random() < sh["p"])
        f = float(g.uniform(sh["f_min"], sh["f_max"]))
        t = float(g.uniform(sh["t_min"], sh["t_max"]))
        p = self.params(idx) if p is None else p
        if not paint or p["view"] not in sh["views"]:
            return None
        _, _, wh, ww = p["win"]
        grid = g.uniform(sh["field_min"], sh["field_max"], grid_shape(wh, ww, int(sh["field_spacing_px"])))
        return {"f": f, "t": t, "grid": grid}

    def paint(self, p: dict, d: dict) -> tuple[np.ndarray, dict]:
        sh = self.shell
        wt, wl, wh, ww = p["win"]
        sl = (slice(wt, wt + wh), slice(wl, wl + ww))
        m = self.maps[p["roi"]]
        field = make_field(d["grid"], wh, ww, sh["field_min"], sh["field_max"])
        return paint_window(self.images[(p["roi"], p["view"])][sl], m.lab[sl], m.depth[sl], m.core[sl],
                            m.matrix[sl], d["f"], d["t"], field, sh["transition_px"])

    def sample(self, idx: int):
        p = self.params(idx)
        d = self.decide(idx, p)
        if d is None:
            return super().sample(idx)
        window, info = self.paint(p, d)
        if not info["painted"]:
            return super().sample(idx)
        return _Window(self, p, window).sample(idx)


# ------------------------------------------------------------------ preview for a human


PREVIEW_FOLD = "outer_Q980_9h_AC"
PREVIEW = (  # (region, view, f, t): training specimens of outer_Q980_9h_AC only
    ("AsCast_Overview_Nital", "bse_high", 0.25, 0.40),
    ("AsCast_Overview_Vilella", "bse_low", 0.55, 0.85),
    ("AsCast_Detail_Nital", "bse_high", 0.80, 0.60),
    ("Q980_0h_WC_Overview_Nital", "bse_high", 0.35, 0.95),
    ("Q980_0h_WC_Overview_Vilella", "bse_low", 0.65, 0.30),
    ("Q980_0h_WC_Detail_Vilella", "bse_high", 0.95, 0.75),
)


def make_preview(out_path: Path, train_data: Path = ROOT / "data/processed_full", show: int = 512) -> list[dict]:
    from ours.common import TrainingAccess, resolve_fold
    from reliable_sem.core import Dataset

    ds = Dataset(train_data)
    access = TrainingAccess(ds, resolve_fold(ds, PREVIEW_FOLD))
    tiles, infos = [], []
    for k, (roi, view, f, t) in enumerate(PREVIEW):
        img = access.image(roi, view)
        m = region_maps(load_shell_labels(access, [roi])[roi], SHELL["erode_px"])
        H, W = img.shape
        wh, ww = min(1024, H), min(1024, W)
        wt, wl = (H - wh) // 2, (W - ww) // 2
        sl = (slice(wt, wt + wh), slice(wl, wl + ww))
        grid = np.random.default_rng([0, k, RNG_TAG]).uniform(SHELL["field_min"], SHELL["field_max"],
                                                                 grid_shape(wh, ww, SHELL["field_spacing_px"]))
        field = make_field(grid, wh, ww, SHELL["field_min"], SHELL["field_max"])
        painted, info = paint_window(img[sl], m.lab[sl], m.depth[sl], m.core[sl], m.matrix[sl], f, t, field,
                                     SHELL["transition_px"])
        ct, cl = (wh - show) // 2, (ww - show) // 2
        a = img[sl][ct : ct + show, cl : cl + show]
        b = painted[ct : ct + show, cl : cl + show]
        pair = []
        for name, arr in (("original", a), ("painted", b)):
            tile = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            txt = f"{roi} {view} {name}" if name == "original" else (
                f"f {f:.2f}  t {t:.2f}  +{info.get('delta', 0):.0f} grey" if info["painted"] else "not painted")
            cv2.rectangle(tile, (0, 0), (show, 26), (0, 0, 0), -1)
            cv2.putText(tile, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
            pair.append(tile)
        pair.insert(1, np.full((show, 4, 3), 255, np.uint8))
        tiles.append(np.hstack(pair))
        infos.append({"roi": roi, "view": view, **{k2: v for k2, v in info.items()}})
        del m
    gap_v = np.full((tiles[0].shape[0], 16, 3), 0, np.uint8)
    rows = [np.hstack([tiles[i], gap_v, tiles[i + 1]]) for i in range(0, len(tiles), 2)]
    gap_h = np.full((16, rows[0].shape[1], 3), 0, np.uint8)
    sheet = np.vstack([x for r in rows for x in (r, gap_h)][:-1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    loaded = {r for r, _ in access.loaded}
    if any(r.startswith("Q980_9h_AC") for r in loaded):
        raise LeakageError("preview loaded a held-out region")
    return infos


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preview", action="store_true", help="write results/e16_shells/preview.png")
    ap.add_argument("--out", default=str(ROOT / "results/e16_shells/preview.png"))
    a = ap.parse_args(argv)
    if not a.preview:
        ap.print_help()
        return 0
    for r in make_preview(Path(a.out)):
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
