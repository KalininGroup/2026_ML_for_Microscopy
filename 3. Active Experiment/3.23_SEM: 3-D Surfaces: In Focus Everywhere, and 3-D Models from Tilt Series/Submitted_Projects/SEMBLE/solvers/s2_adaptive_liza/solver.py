"""S2, Liza's adaptive method (branch liza/s2-adaptive-focus), run on the session the app provides.

focus.py holds her focus measures, stack planning and reconstruction, and silk_slopes.py her height refinement,
both unchanged. Her script opens its own session on a private microscope; this file is the same sequence as her
adaptive.run(), on ep.session instead:
  1. nine InLens scout frames over the nominal relief find where the textured surface is;
  2. tin (S2-a, S2-b): a coordinate search tunes the X and Y stigmators;
  3. a focus stack planned from the scouts, recorded with InLens and SE2;
  4. height from the summed focus curves, refined with the four aBSD segments at two planes.
Left out, on purpose: her practice-only steps after scoring (the reference maps and the reports).
"""
import sys
from pathlib import Path

import numpy as np

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)


class S2AdaptiveLiza:
    name = "s2_adaptive_liza"
    tasks = ("S2",)
    params = {"tune_stigmators": True}      # tin only (S2-a, S2-b): 12 extra frames

    def solve(self, ep, params):
        import focus as A                                       # her functions: energy, isotropic, plan, reconstruct
        from acquisition import silk, stacks
        from mlm3.sem.api import image_angle_deg
        from silk_slopes import refine

        s, task = ep.session, ep.task
        t = s.twin
        stage = t.GetStagePosition()
        if abs(silk.read(t, "AP_APERTURESIZE") * 1e6 - 20) > .1:
            silk.write(t, "DP_APERTURE", 0)
        for axis in ("AP_STIG_X", "AP_STIG_Y"):
            silk.write(t, axis, 0.)
        for param in ("AP_BRIGHTNESS", "AP_CONTRAST"):
            silk.write(t, param, 46. if task == "S2-a" else 50.)
        w0 = 1000 * stacks.setup_s2(s, detector="InLens", petar=True)
        dof, relief, win = A.settings[task]
        paper = task in ("S2-c", "S2-d")
        records, cache = [], {}

        def shot(det, x, seg=None):
            key = (det, round(float(x), 6), seg, tuple(silk.read(t, k) for k in ("AP_STIG_X", "AP_STIG_Y")))
            if key not in cache:
                silk.write(t, "DP_DETECTOR_TYPE", det)
                if seg:
                    silk.write(t, "DP_ABSD_SEGMENT", seg)
                f, r = silk.grab(s, w0 - x * .001, det)
                if stage != t.GetStagePosition():
                    raise RuntimeError("the stage moved during the stack")
                records.append(dict(r, detector=det, segment=seg))
                cache[key] = (f, r["wd_mm"])
            return cache[key]

        pad = max(6, relief * .16)
        planes = np.linspace(-pad, relief + pad, 9)             # relative Z rises towards the column: WD falls
        measure = A.energy if paper else A.isotropic
        ep.progress("scouting the surface (9 frames)")
        scout = np.stack([measure(shot("InLens", x)[0], win)[::16, ::16] for x in planes])
        if not paper and params["tune_stigmators"]:
            ep.progress("tuning the stigmators (12 frames)")
            x = planes[np.argmax(np.median(scout, axis=(1, 2)))]
            for step in (4., 1.5):
                for axis in ("AP_STIG_X", "AP_STIG_Y"):
                    center = silk.read(t, axis)
                    trials = []
                    for value in (center - step, center, center + step):
                        silk.write(t, axis, float(value))
                        f, r = silk.grab(s, w0 - x * .001, "InLens")
                        records.append(dict(r, detector="InLens", segment=None))
                        trials.append((float(np.median(A.isotropic(f, win)[::8, ::8])), value))
                    silk.write(t, axis, float(max(trials)[1]))
        z = A.plan(scout, planes, dof)
        total = len(records) + 2 * len(z) + 8
        ep.progress("recording the focus stack with InLens and SE2 (%d planes)" % len(z), total)
        stacks2 = [[shot(det, x) for x in z] for det in ("InLens", "SE2")]
        frames = [[p[0] for p in stack] for stack in stacks2]
        h, mask, src, lens, img = A.reconstruct(frames, z, win, paper)
        wd = np.array([p[1] for p in stacks2[int(paper)]], dtype="f")[src]
        span = float(z[-1] - z[0])
        bsd_z = z[[len(z) // 4, -1 - len(z) // 4]]
        ep.progress("recording the four aBSD segments at two planes", total)
        q = [np.stack([shot("aBSD", x, seg)[0] for seg in "ABCD"]) for x in bsd_z]
        w = np.clip((h + z[0] - bsd_z[0]) / np.ptp(bsd_z), 0, 1).astype("f")
        bsd = q[0] * (1 - w) + q[1] * w
        ep.progress("refining the height map", total)
        final, details = refine(h, lens, mask, bsd, image_angle_deg(t), records[0]["pixel_nm"] / 1000,
                                Path(ep.workdir), span, min(2, dof * .1))
        final[mask] = h[mask]
        ep.log("adaptive", planes_um=[float(v) for v in z], bsd_planes_um=[float(v) for v in bsd_z],
               frames=len(records), stig=[silk.read(t, k) for k in ("AP_STIG_X", "AP_STIG_Y")], **details)
        return {"image": np.asarray(img, np.uint8), "focus_wd_mm": wd.astype(np.float32),
                "height_um": np.asarray(final, np.float32)}


SOLVER = S2AdaptiveLiza()
