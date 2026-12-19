"""Challenge 3.23: template solution (the example notebooks' baselines, without truth). Copy it and replace the bodies.

Check it as the organisers run it:

    python sem_3d_surface/evaluate.py --solution sem_3d_surface/solution.py --task S2-a --seeds 3 7 12

Rules (README, "Final evaluation"): only the SmartSEM calls on ``session.twin`` (plus TwinColumn / TwinProbe), no
truth; trained weights are loaded, not trained, here; an LLM only through LLM_BASE_URL / LLM_MODEL / LLM_API_KEY.
"""
import numpy as np
from scipy.ndimage import laplace, median_filter, uniform_filter

from mlm3.sem import grab, image_angle_deg, set_kv
from mlm3.sem.score import S2_TASKS, S3_TASKS, heightmap_mesh

STORES = ["1024 * 768", "512 * 384", "2048 * 1536"]


def _focus_stack(twin, wd0_m, heights_um):
    """Frames at WD = wd0 - height for every height; per pixel the sharpest frame. Returns fused image, WD per pixel
    (m, as reported), height per pixel (um, from wd0)."""
    wds = wd0_m - np.asarray(heights_um) * 1e-6
    stack = []
    for wd in wds:
        twin.Set("AP_WD", float(wd)); stack.append(grab(twin).astype(np.float32))
    stack = np.array(stack)
    sharp = np.array([uniform_filter(laplace(uniform_filter(f, 2)) ** 2, 25) / (uniform_filter(f, 25) + 1)
                      for f in stack])
    k = median_filter(np.argmax(sharp, axis=0), 15)
    fused = np.take_along_axis(stack, k[None], 0)[0]
    wd_px = wds[k]
    return fused, wd_px, (wd0_m - wd_px) * 1e6


def solve_s2(session):
    """All-in-focus image, WD per pixel (mm, as reported) and height map (um) of the task field. The scored field is
    the last frame grabbed: grab it last, at the task's magnification and position."""
    twin = session.twin
    T = S2_TASKS[session.task]
    twin.Set("DP_IMAGE_STORE", STORES[T["store"]]); twin.Set("AP_MAG", T["mag"]); twin.Execute("CMD_SCANRATE5")
    twin.Set("DP_APERTURE", 0)                                   # 20 um: smaller apertures score 0
    wd0 = float(twin.Get("AP_WD", 0)[1])                         # near the stub surface (height 0)
    lo, hi = {"tin_balls": (-2.0, 12.0), "paper": (-12.0, 72.0)}[T["specimen"]]
    step = {"tin_balls": 2.0, "paper": 8.0}[T["specimen"]]       # about half the depth of field at 20 um
    fused, wd_px, height = _focus_stack(twin, wd0, np.arange(hi, lo - 1e-9, -step))
    twin.Set("AP_WD", float(np.median(wd_px))); grab(twin)      # the scored field, grabbed last
    return dict(image=fused.astype(np.uint8), focus_wd_mm=wd_px * 1e3, height_um=height)


def solve_s3(session, out_path):
    """A 3-D model (PLY, um, region frame) of the task's region: here a top-view height map from focus."""
    twin = session.twin
    T = S3_TASKS[session.task]
    field_um = 1.3 * T["roi_um"]
    set_kv(twin, 5.0); twin.Set("DP_IMAGE_STORE", "512 * 384")
    twin.Set("AP_MAG", 1003.4e-3 / (field_um * 1e-6)); twin.Execute("CMD_SCANRATE5")
    px_um = float(twin.Get("AP_PIXEL_SIZE", 0)[1]) * 1e6
    angle = image_angle_deg(twin)
    session.goto_region(0)                                       # region centre under the beam, focused on the stub
    wd0 = float(twin.Get("AP_WD", 0)[1])
    top = max(1.0, 0.6 * T["roi_um"])                            # the specimens stand up to about their size
    _, _, height = _focus_stack(twin, wd0, np.linspace(top, -0.2 * top, 13))
    heightmap_mesh(height, px_um, out_path, angle_deg=angle)
