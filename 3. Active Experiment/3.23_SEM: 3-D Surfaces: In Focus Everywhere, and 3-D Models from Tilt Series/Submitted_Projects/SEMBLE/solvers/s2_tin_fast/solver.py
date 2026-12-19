"""S2 tin balls (S2-a, S2-b), fast: Petar's ball model on frames recorded at the fastest scan, plus a survey frame
that shows the balls cut by the border of the task field whole.

Sequence (SmartSEM calls on ep.session only):
  1. a coarse InLens scout on small frames finds the substrate focus and the height range;
  2. S2-b: the stigmators from 5 images at the substrate focus (Petar's paraboloid);
  3. one survey frame at a lower magnification, same centre: balls cut by the border of the task field are whole
     there (survey.py);
  4. the four aBSD segments and an InLens focus stack at the task setting, at scan rate 0 (0.46 s a full frame);
  5. height map: substrate from focus, balls as spheres resting on it from the aBSD sum (reconstruction/s2_ball),
     the border balls replaced by the spheres fitted in the survey frame;
  6. more task frames only if a ball is taller than the stack reaches (the in-focus check), so that the last frame
     grabbed is a task frame.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DOF_UM = {"S2-a": 4.0, "S2-b": 2.0}        # depth of field at the target, 20 um aperture (organisers' table)
HALF_WINDOW_UM = {"S2-a": 3.0, "S2-b": 1.6}   # a pixel counts as in focus within this distance of a frame (margin kept)
STEP_UM = {"S2-a": 3.0, "S2-b": 1.2}       # stack step (Petar)
WINDOW_UM = (-12.0, 14.0)                  # scout window around the starting working distance
OFFSETS = {"S2-a": (-1, 0, 1, 2)}          # S2-a stack planes in steps from the substrate focus
ABSD_ABOVE_UM = 2.0
SURVEY_ZOOM = {"S2-a": 2.5, "S2-b": 3.0}   # survey field = task field x this


class S2TinFast:
    name = "s2_tin_fast"
    label = "S2 Tin Balls"
    tasks = ("S2-a", "S2-b")
    params = {"scan_rate": 0, "scout_rate": 0, "survey": "S2-a", "estimate_stigmators": True, "focus_ds": 8, "survey_zoom": 0.0, "stig_rate": 3, "rate_b": 2}

    def __init__(self):
        self.last = None

    def solve(self, ep, params):
        from acquisition import silk, stacks
        from reconstruction.s2_ball import pipeline
        from reconstruction.s2_ball.focus import energy
        import model
        import survey

        s, task = ep.session, ep.task
        t = s.twin
        sem, tasks = stacks._mlm3()
        mag = tasks[task]["mag"]
        rate = int(params["rate_b"]) if task == "S2-b" else int(params["scan_rate"])
        stage = t.GetStagePosition()
        for axis in ("AP_STIG_X", "AP_STIG_Y"):
            silk.write(t, axis, 0.0)
        w0 = 1000 * stacks.setup_s2(s, detector="InLens", petar=True)          # mm; 20 um aperture, task store
        full = t.Get("DP_IMAGE_STORE", 0)[1]
        timing = {}

        def mark(k):
            timing[k] = round(float(s.clock_s), 3)

        def move(h_um, m=mag):
            silk.write(t, "AP_WD", (w0 - h_um * 1e-3) * 1e-3)
            silk.write(t, "AP_MAG", m)

        def frame(h_um, store=None, m=mag):
            if store is not None:
                t.Set("DP_IMAGE_STORE", store)
            move(h_um, m)
            return np.asarray(sem.grab(t), np.uint8)

        # 1. scout
        t.Execute("CMD_SCANRATE%d" % int(params["scout_rate"]))
        dof = DOF_UM[task]
        sstep = max(dof, (WINDOW_UM[1] - WINDOW_UM[0]) / 12.0)
        sh = np.arange(WINDOW_UM[1], WINDOW_UM[0] - 1e-9, -sstep)
        ep.progress("scouting the surface (%d small frames)" % len(sh))
        E = energy([frame(h, "512 * 384") for h in sh], 1.0, 15)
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
        mark("scout")

        # 2. stigmators (S2-b)
        t.Execute("CMD_SCANRATE%d" % rate)
        q, image0 = np.zeros(2), None
        if task == "S2-b" and params["estimate_stigmators"]:
            ep.progress("estimating the stigmators (5 images)")
            st = pipeline.CFG["stig"]["step"]
            settings = [(0.0, 0.0), (st, 0.0), (-st, 0.0), (0.0, st), (0.0, -st)]
            t.Execute("CMD_SCANRATE%d" % int(params["stig_rate"]))
            images = []
            for x, y in settings:
                silk.write(t, "AP_STIG_X", x)
                silk.write(t, "AP_STIG_Y", y)
                images.append(frame(h_sub, "1024 * 768"))
            q, _ = pipeline.stig_estimate(np.array(settings), np.array(images))
            image0 = images[0]
            silk.write(t, "AP_STIG_X", float(q[0]))
            silk.write(t, "AP_STIG_Y", float(q[1]))
            t.Execute("CMD_SCANRATE%d" % rate)
        mark("stig")

        # 3. survey frame, full store, lower magnification, focused near the rims of the large balls
        zoom = float(params["survey_zoom"]) or SURVEY_ZOOM[task]
        wide = None
        h_wide = h_sub + 0.5 * min(max(hi - h_sub, 0.0), 8.0)
        use_survey = task in str(params["survey"]).replace(" ", "").split(",")
        if use_survey:
            ep.progress("survey frame (x%.1f field)" % zoom)
            wide = frame(h_wide, full, mag / zoom)
        mark("survey")

        # 4. stack heights; aBSD first, so that the last frame grabbed is an InLens task frame
        step = STEP_UM[task]
        if task in OFFSETS:
            heights = h_sub + step * np.array(OFFSETS[task], float)[::-1]
            absd_h = h_sub + ABSD_ABOVE_UM
        else:
            n = max(3, int(math.ceil((hi - lo) / step)) + 1)
            heights = np.linspace(hi, lo, n)
            absd_h = 0.5 * (lo + hi)
        ep.progress("recording the four aBSD segments")
        t.Set("DP_IMAGE_STORE", full)
        silk.write(t, "DP_DETECTOR_TYPE", "aBSD")
        absd = []
        for seg in "ABCD":
            silk.write(t, "DP_ABSD_SEGMENT", seg)
            move(absd_h)
            absd.append(np.asarray(sem.grab(t), np.uint8))
        silk.write(t, "DP_DETECTOR_TYPE", "InLens")
        mark("absd")

        frames, wds = [], []

        def grab(h):
            # silk.grab checks seven read-backs before and after every frame (about 0.3 s a frame on the team
            # server); here the settings are checked once (below) and only the WD is read back with each frame
            move(h)
            f = np.asarray(sem.grab(t), np.uint8)
            if f.shape != (1536, 2048):
                raise RuntimeError("unexpected frame shape %s" % (f.shape,))
            frames.append(f)
            wds.append(float(silk.read(t, "AP_WD")) * 1e3)

        if abs(silk.read(t, "AP_APERTURESIZE") * 1e6 - 20) > 0.1 or str(silk.read(t, "DP_DETECTOR_TYPE")) != "InLens":
            raise RuntimeError("the stack needs the 20 um aperture and the InLens detector")

        for j, h in enumerate(heights):
            ep.progress("focus stack, frame %d of %d" % (j + 1, len(heights)))
            grab(float(h))
        mark("stack")

        # 5. height map
        ep.progress("fitting the balls")
        pixel_nm = float(t.Get("AP_PIXEL_SIZE", 0)[1]) * 1e9
        F = np.array(frames, np.uint8)
        height, info = model.height_map(F, heights, np.array(absd), pixel_nm, image0, ds=int(params["focus_ds"]))
        height = np.asarray(height, np.float32)
        h_model = height.copy()
        sv = {}
        if wide is not None:
            ref = F[int(np.argmin(np.abs(heights - h_wide)))]
            height, sv = survey.fix_border(height, np.array(absd), ref, wide, zoom, pixel_nm, shift=info["shift"])
        mark("model")

        # 6. more task frames where the surface is beyond the reach of the stack (in-focus check)
        hw = HALF_WINDOW_UM[task]
        all_h = list(heights)
        extra = []
        for _ in range(6):
            reach = np.min(np.abs(height[None] - np.array(all_h, np.float32)[:, None, None]), axis=0)
            far = reach > hw
            if far.mean() < 2e-4:
                break
            top = float(np.percentile(height[far], 99.9)) if far.any() else 0.0
            nxt = max(all_h) + 2 * hw * 0.95
            if top < max(all_h):                    # below the stack: one frame under it
                nxt = min(all_h) - 2 * hw * 0.95
            ep.progress("extra frame at %+.1f um" % nxt)
            grab(nxt)
            all_h.append(nxt)
            extra.append(nxt)
        if stage != t.GetStagePosition():
            raise RuntimeError("the stage moved during the stack")
        mark("extra")
        hh = np.array(all_h, np.float32)
        nearest = np.abs(hh[:, None, None] - height[None]).argmin(0)
        F = np.array(frames, np.uint8)
        image = np.take_along_axis(F, nearest[None], 0)[0]
        ep.log("tin_fast", heights_um=[float(v) for v in all_h], extra_um=extra, substrate_focus_um=h_sub,
               balls=info["balls"], stig=[float(v) for v in q], pixel_nm=pixel_nm, timing=timing,
               survey={k: v for k, v in sv.items() if not isinstance(v, np.ndarray)})
        self.last = dict(frames=F, heights=hh, wds=np.array(wds), absd=np.array(absd), wide=wide, zoom=zoom,
                         h_model=h_model, height=height, shift=np.array(info["shift"], float), pixel_nm=pixel_nm, image0=image0, h_wide=h_wide, timing=timing)
        mark("done")
        return {"image": image, "focus_wd_mm": np.array(wds, np.float32)[nearest], "height_um": height}


SOLVER = S2TinFast()
