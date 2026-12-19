"""S2 silk paper: heights from sharp edges in a large-aperture stack (reconstruction/silk_edges.py).

  1. 120 um aperture (allowed: "20 um or larger"): 8 planes (S2-c) or 22 (S2-d) over the paper's relief;
  2. the height map from that stack;
  3. 20 um aperture: frames at the heights the map needs; the delivered image and the reported working distance of
     each pixel come from these. The last frame grabbed is a full task frame at 20 um.
"""
import numpy as np

from reconstruction import silk_edges

# large-aperture stack, heights above the starting working distance. S2-c has the larger field depth: 12 um steps are
# enough (8 planes). S2-d needs 4 um (22 planes): coarser steps made its error depend on where the planes fell.
PLANES_UM = {"S2-c": np.arange(72.0, -12.01, -12.0), "S2-d": np.arange(72.0, -12.01, -4.0)}
# 20 um aperture image frames. A frame is in focus about +-20 um around its height at the S2-c target but only
# +-4 um at S2-d; only the heights the map needs are recorded.
IMAGE_UM = {"S2-c": np.array((58.0, 35.0, 12.0)), "S2-d": np.arange(72.0, -12.01, -6.0)}


class SilkEdges:
    name = "silk_edges"
    label = "silk_sharp_edges"
    tasks = ("S2-c", "S2-d")
    params = {"aperture_um": 120.0, "hole_pct": 4.0}

    def solve(self, ep, params):
        from acquisition import silk, stacks

        s, t = ep.session, ep.session.twin
        sem, tasks = stacks._mlm3()
        mag = tasks[ep.task]["mag"]
        stage = t.GetStagePosition()
        for axis in ("AP_STIG_X", "AP_STIG_Y"):
            silk.write(t, axis, 0.0)
        w0 = 1000 * stacks.setup_s2(s, detector="InLens", petar=True)          # mm
        apertures = [float(a) for a in sem.CAL["apertures_um"]]
        if float(params["aperture_um"]) < 20:
            raise ValueError("aperture_um must be 20 or larger")
        planes = PLANES_UM[ep.task]
        total = len(planes) + 1

        t.Set("DP_APERTURE", apertures.index(float(params["aperture_um"])))
        t.Execute("CMD_SCANRATE3")
        stack = []
        for i, h in enumerate(planes):
            ep.progress("large-aperture stack, frame %d of %d" % (i + 1, len(planes)), total)
            silk.write(t, "AP_WD", (w0 - h * 1e-3) * 1e-3)
            silk.write(t, "AP_MAG", mag)
            stack.append(np.asarray(sem.grab(t), np.uint8))

        pixel_um = float(t.Get("AP_PIXEL_SIZE", 0)[1]) * 1e6
        ep.progress("heights from the sharp edges", total)
        height = silk_edges.reconstruct(stack, planes, pixel_um, hole_pct=float(params["hole_pct"]))

        candidates = IMAGE_UM[ep.task].astype(np.float32)
        nearest = np.abs(candidates[:, None, None] - height[None]).argmin(0)
        share = np.bincount(nearest.ravel(), minlength=len(candidates)) / nearest.size
        image_um = candidates[share > 0.005]
        nearest = np.abs(image_um[:, None, None] - height[None]).argmin(0)
        total = len(planes) + len(image_um)
        t.Set("DP_APERTURE", apertures.index(20.0))
        image, wd = np.zeros(height.shape, np.uint8), np.zeros(height.shape, np.float32)
        for i, h in enumerate(image_um):
            ep.progress("image frame %d of %d at 20 um" % (i + 1, len(image_um)), total)
            f, rec = silk.grab(s, w0 - float(h) * 1e-3, "InLens")
            image[nearest == i] = np.asarray(f, np.uint8)[nearest == i]
            wd[nearest == i] = rec["wd_mm"]
        if stage != t.GetStagePosition():
            raise RuntimeError("the stage moved during the stack")
        t.Execute("CMD_SCANRATE5")

        ep.log("silk_edges", planes_um=[float(v) for v in planes], image_um=[float(v) for v in image_um], pixel_um=pixel_um)
        return {"image": image, "focus_wd_mm": wd, "height_um": height}


SOLVER = SilkEdges()
