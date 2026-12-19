"""S3 baseline: a focus stack seen from the top (0 deg tilt) over the region, the sharpest frame per pixel gives
the height, and the height map becomes a mesh. It cannot see sides or overhangs; it is the floor for S3."""
import numpy as np
from scipy.ndimage import laplace, median_filter, uniform_filter

from mlm3.sem import CAL, grab, image_angle_deg
from mlm3.sem.score import heightmap_mesh

# Rough relief (um above the stub surface) per task, from the specimen table of the challenge README.
RELIEF_UM = {"S3-a": 0.6, "S3-b": 10.0, "S3-c": 6.0, "S3-d": 1.2}


def _sharpness(img, window):
    f = uniform_filter(np.asarray(img, float), 2)
    return uniform_filter(laplace(f) ** 2, window) / (uniform_filter(f, window) + 1.0)


def _peak(values, xs):
    """x of the maximum of values(xs), refined by a parabola through the three points around it."""
    k = int(np.clip(np.argmax(values), 1, len(values) - 2))
    a, b, c = values[k - 1], values[k], values[k + 1]
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if den < 0 else 0.0
    return float(xs[k] + np.clip(off, -1, 1) * (xs[1] - xs[0]))


class S3TopviewBaseline:
    name = "s3_topview_baseline"
    tasks = ("S3",)
    params = {
        "store": "1024 * 768",          # frame size of the fine stack
        "field_factor": 1.3,            # field width / region width
        "aperture_um": 60.0,            # a large aperture gives a small depth of field, so sharper heights
        "n_coarse": 7,                  # 512 x 384 frames to find the focus first (the WD read-back is off)
        "margin_um": 8.0,               # coarse search range beyond the relief, both sides
        "n_frames": 9,                  # frames of the fine stack
        "relief_um": 0.0,               # 0: the task's default (RELIEF_UM)
        "window_px": 15,                # sharpness window
        "mesh_step": 2,                 # take every n-th pixel of the height map for the mesh
    }

    def solve(self, ep, p):
        s = ep.session
        twin = s.twin
        roi = float(ep.spec["roi_um"])
        relief = float(p["relief_um"]) or RELIEF_UM.get(ep.task, 5.0)
        ap = list(CAL["apertures_um"])
        twin.Set("DP_APERTURE", ap.index(min(ap, key=lambda a: abs(a - float(p["aperture_um"])))))
        twin.Set("AP_MAG", 1003.4e-3 / (float(p["field_factor"]) * roi * 1e-6))
        twin.Execute("CMD_SCANRATE5")
        twin.Set("DP_DETECTOR_TYPE", "InLens")
        s.goto_region(0)                                  # region centre under the beam, focused near the stub
        wd0 = float(twin.Get("AP_WD", 0)[1])              # m

        # coarse: where is the field in focus as a whole
        twin.Set("DP_IMAGE_STORE", "512 * 384")
        h_c = np.linspace(relief + float(p["margin_um"]), -float(p["margin_um"]), int(p["n_coarse"]))
        sh = []
        for h in h_c:
            twin.Set("AP_WD", wd0 - h * 1e-6)
            sh.append(float(np.mean(_sharpness(grab(twin), 7))))
        h0 = _peak(np.array(sh)[::-1], h_c[::-1])
        ep.log("coarse_focus", height_um=h0, sharpness=sh)

        # fine stack around it, covering the relief
        twin.Set("DP_IMAGE_STORE", p["store"])
        pad = 0.2 * relief
        h_f = np.linspace(h0 + relief + pad, h0 - 0.5 * relief - pad, int(p["n_frames"]))
        frames = []
        for h in h_f:
            twin.Set("AP_WD", wd0 - h * 1e-6)
            frames.append(grab(twin))
        S = np.array([_sharpness(f, int(p["window_px"])) for f in frames])
        k = np.argmax(S, axis=0)
        # parabola between neighbouring frames for a height finer than the step
        kk = np.clip(k, 1, len(h_f) - 2)
        a, b, c = (np.take_along_axis(S, (kk + d)[None], 0)[0] for d in (-1, 0, 1))
        den = a - 2 * b + c
        off = np.where(den < 0, 0.5 * (a - c) / np.where(den < 0, den, -1.0), 0.0)
        step = h_f[1] - h_f[0]
        height = h_f[kk] + np.clip(off, -1, 1) * step
        height = median_filter(height, 5)

        px_um = float(twin.Get("AP_PIXEL_SIZE", 0)[1]) * 1e6
        m = int(p["mesh_step"])
        hm = height[::m, ::m]
        path = str(ep.workdir / "model.ply")
        heightmap_mesh(hm, px_um * m, path, angle_deg=image_angle_deg(twin))
        ep.log("mesh", vertices=int(hm.size), pixel_um=px_um * m, height_range_um=[float(hm.min()), float(hm.max())])
        return {"model_path": path}


SOLVER = S3TopviewBaseline()
