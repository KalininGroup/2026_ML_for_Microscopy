"""S2 tin balls, Petar's method (reconstruction/s2_ball), run on the session the app provides.

The capture sequence follows his live script (reconstruction/s2_ball/tools/s2b_live.py), without its practice-only
parts (own session, cached depth of field, scoring). The reconstruction is his package, unchanged:
  1. a coarse InLens scout finds the height range and the substrate focus;
  2. S2-b: the stigmators are estimated from 5 images at the substrate focus and applied;
  3. the four aBSD segments at full size;
  4. a full-size InLens focus stack: S2-a four planes around the substrate at a faster scan, S2-b the whole range;
  5. substrate level from focus, balls from the aBSD sum image (pipeline.height_map).
"""
import math

import numpy as np

from reconstruction.s2_ball import pipeline
from reconstruction.s2_ball.focus import energy

DOF_UM = {"S2-a": 4.0, "S2-b": 2.0}       # depth of field at the target, 20 um aperture (organisers' table)
STEP_UM = {"S2-a": 3.0, "S2-b": 1.2}      # stack step (his README)
WINDOW_UM = (-12.0, 14.0)                 # scout window around the starting working distance
OFFSETS = {"S2-a": (-1, 0, 1, 2)}         # stack planes in steps from the substrate focus (-3 ... +6 um)
ABSD_ABOVE_UM = 2.0                       # height of the aBSD set above the substrate (tasks in OFFSETS)
SCAN_RATE = {"S2-a": 3, "S2-b": 5}        # CMD_SCANRATEn of the stack: 3 is 1.5 s a full frame, 5 is 5.4 s


class PetarNoTechnicalSkill:
    name = "petar_notechnicalskill"
    label = "fasteststst_Petars"
    tasks = ("S2-a", "S2-b")              # tin balls only: the method models spheres on a flat substrate
    params = {"step_um": 0.0, "estimate_stigmators": True}     # step 0: the task's own step; stigmators: S2-b only

    def solve(self, ep, params):
        from acquisition import silk, stacks

        s, task = ep.session, ep.task
        t = s.twin
        sem, tasks = stacks._mlm3()
        mag = tasks[task]["mag"]
        stage = t.GetStagePosition()
        for axis in ("AP_STIG_X", "AP_STIG_Y"):
            silk.write(t, axis, 0.0)
        w0 = 1000 * stacks.setup_s2(s, detector="InLens", petar=True)          # mm
        full = t.Get("DP_IMAGE_STORE", 0)[1]

        def move(h_um):
            silk.write(t, "AP_WD", (w0 - h_um * 1e-3) * 1e-3)
            silk.write(t, "AP_MAG", mag)

        def small(h_um, store):
            t.Set("DP_IMAGE_STORE", store)
            move(h_um)
            return np.asarray(sem.grab(t), np.uint8)

        def grab(h_um):
            f, rec = silk.grab(s, w0 - h_um * 1e-3, "InLens")
            if stage != t.GetStagePosition():
                raise RuntimeError("the stage moved during the stack")
            return np.asarray(f, np.uint8), float(rec["wd_mm"])

        # 1. scout
        dof = DOF_UM[task]
        sstep = max(dof, (WINDOW_UM[1] - WINDOW_UM[0]) / 12.0)
        sh = np.arange(WINDOW_UM[1], WINDOW_UM[0] - 1e-9, -sstep)
        ep.progress("scouting the surface (%d small frames)" % len(sh))
        E = energy([small(h, "512 * 384") for h in sh], 1.0, 15)
        fl = np.percentile(E, 10, axis=0)
        k = E.argmax(0)
        conf = (E.max(0) - fl) / (fl + 1e-6)
        hp = sh[k][conf > np.percentile(conf, 50)]
        lo = max(float(np.percentile(hp, 1)) - 0.5 * dof, WINDOW_UM[0])
        hi = min(float(np.percentile(hp, 99)) + 0.5 * dof, WINDOW_UM[1])
        em = E.reshape(len(E), -1).mean(1)
        i = int(em.argmax())
        h_sub = float(sh[i])
        if 0 < i < len(em) - 1:
            a, b, c = em[i - 1], em[i], em[i + 1]
            d = a - 2 * b + c
            if abs(d) > 1e-12:
                h_sub = float(sh[i] + 0.5 * (a - c) / d * (sh[i + 1] - sh[i]))
        h_sub = float(np.clip(h_sub, sh.min(), sh.max()))
        del E

        # 2. stigmator (S2-b)
        q, image0 = np.zeros(2), None
        if task == "S2-b" and params["estimate_stigmators"]:
            ep.progress("estimating the stigmators (5 images)")
            st = pipeline.CFG["stig"]["step"]
            settings = [(0.0, 0.0), (st, 0.0), (-st, 0.0), (0.0, st), (0.0, -st)]
            images = []
            for x, y in settings:
                silk.write(t, "AP_STIG_X", x)
                silk.write(t, "AP_STIG_Y", y)
                images.append(small(h_sub, "1024 * 768"))
            q, _ = pipeline.stig_estimate(np.array(settings), np.array(images))
            image0 = images[0]
            silk.write(t, "AP_STIG_X", float(q[0]))
            silk.write(t, "AP_STIG_Y", float(q[1]))

        # 3. heights of the stack. S2-a: four frames around the substrate (the balls come from the aBSD, the
        # stack only has to place the substrate and keep each pixel within the depth of field). S2-b: the whole range.
        step = float(params["step_um"]) or STEP_UM[task]
        if task in OFFSETS:
            heights = h_sub + step * np.array(OFFSETS[task], float)[::-1]
            absd_h = h_sub + ABSD_ABOVE_UM
        else:
            n = max(3, int(math.ceil((hi - lo) / step)) + 1)      # the focus peak needs 3 planes
            heights = np.linspace(hi, lo, n)
            absd_h = 0.5 * (lo + hi)
        n = len(heights)
        total = len(sh) + (5 if image0 is not None else 0) + 4 + n

        # 4. aBSD segments first, so that the last frame grabbed is a full InLens frame of the stack
        ep.progress("recording the four aBSD segments", total)
        t.Set("DP_IMAGE_STORE", full)
        silk.write(t, "DP_DETECTOR_TYPE", "aBSD")
        absd = []
        for seg in "ABCD":
            silk.write(t, "DP_ABSD_SEGMENT", seg)
            move(absd_h)
            absd.append(np.asarray(sem.grab(t), np.uint8))
        silk.write(t, "DP_DETECTOR_TYPE", "InLens")

        # 5. the stack, at a faster scan where the noise does not cost accuracy
        t.Execute("CMD_SCANRATE%d" % SCAN_RATE[task])
        frames, wds = [], []
        for j, h in enumerate(heights):
            ep.progress("focus stack, frame %d of %d" % (j + 1, n), total)
            f, wd = grab(float(h))
            frames.append(f)
            wds.append(wd)
        frames = np.array(frames, np.uint8)
        t.Execute("CMD_SCANRATE5")

        # 6. height map; image and working distance of each pixel from the recorded frame nearest its height
        ep.progress("fitting the balls", total)
        pixel_nm = float(t.Get("AP_PIXEL_SIZE", 0)[1]) * 1e9
        height, info = pipeline.height_map(frames, heights, np.array(absd), pixel_nm, image0)
        height = np.asarray(height, np.float32)
        nearest = np.abs(heights[:, None, None].astype(np.float32) - height[None]).argmin(0)
        image = np.take_along_axis(frames, nearest[None], 0)[0]
        ep.log("petar_ball_model", heights_um=[float(v) for v in heights], substrate_focus_um=h_sub,
               balls=info["balls"], cut_balls=info["ncut"], shift_px=[float(v) for v in info["shift"]],
               stig=[float(v) for v in q], pixel_nm=pixel_nm)
        return {"image": image, "focus_wd_mm": np.array(wds, np.float32)[nearest], "height_um": height}


SOLVER = PetarNoTechnicalSkill()
