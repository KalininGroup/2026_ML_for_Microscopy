"""S2, bottom-up: find the substrate, correct the astigmatism, then record only the frames the surface needs.

Tin balls (S2-a, S2-b), every call a SmartSEM call on ep.session:
  1. Coarse bottom search on small frames (512 x 384, 0.4 s each): nine working distances 3 um apart; the one with
     the most focus energy is near the substrate.
  2. Astigmatism on medium frames (1024 x 768, 1.4 s each): a focus sweep around the bottom gives the two line foci
     (core.astigmatism). If they are further apart than the tolerance, both stigmators are set in one step from the
     measured vector and a shorter sweep checks the result (one more frame measures how far the stigmators moved
     the image); the stigmator response is updated from that check before
     any further step.
  3. Full frames (the task setting) on a lattice of working distances from the bottom upward, as far as the balls
     reach (core.run): bottom, one below, two above, more while detail is still getting sharper or a ball is taller.
  4. Height model: substrate plane plus spheres (core.model). The last frame grabbed is a full task frame.
Silk paper (S2-c, S2-d) has no substrate and no spheres: there this solver runs the team's stack method unchanged.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# per task: lattice step of the full frames (um), depth of field at the target (um, 20 um aperture, organisers'
# table), step of the astigmatism sweep (um), tolerance on the line-focus separation (um)
# "stig": the stigmator response, astigmatism vector (um, as core.astigmatism measures it on 1024 x 768 frames) per
# percent of AP_STIG_X (first column) and AP_STIG_Y (second). Measured on the microscope with SmartSEM calls only:
# one sweep at stigmators (0, 0), one at (3, 0), one at (0, 3) (S2-a seed 15, S2-b seed 1). It is a starting value:
# every correction is checked by a new sweep and the matrix is updated from what the step really did (Broyden).
TIN = {"S2-a": dict(step=3.0, dof=4.0, sweep=1.5, tol=1.0, stig=[[-0.203, -0.317], [0.773, -0.223]]),
       "S2-b": dict(step=1.35, dof=2.0, sweep=1.2, tol=0.5, stig=[[-0.353, -0.593], [0.853, -0.160]])}


class S2BottomUp:
    name = "s2_bottom_up"
    tasks = ("S2",)
    params = {"correct_astigmatism": True, "max_stig_steps": 3, "brightness": 46.0, "contrast": 46.0}

    def solve(self, ep, params):
        if ep.task not in TIN:
            from acquisition import run_s2
            ep.progress("silk paper: the team's stack method")
            result, _meta = run_s2.run(ep.session, step_factor=0.5, adaptive=True, petar_stack=True)
            return result
        import core
        from acquisition import silk, stacks

        s, task, cfg = ep.session, ep.task, TIN[ep.task]
        t = s.twin
        sem, tasks = stacks._mlm3()
        mag = tasks[task]["mag"]
        stage = t.GetStagePosition()
        if abs(silk.read(t, "AP_APERTURESIZE") * 1e6 - 20) > .1:
            silk.write(t, "DP_APERTURE", 0)
        for axis in ("AP_STIG_X", "AP_STIG_Y"):
            silk.write(t, axis, 0.)
        silk.write(t, "AP_BRIGHTNESS", float(params["brightness"]))
        silk.write(t, "AP_CONTRAST", float(params["contrast"]))
        w0 = 1000 * stacks.setup_s2(s, detector="InLens", petar=False)          # mm, near the stub surface
        full = "2048 * 1536"

        def small(h_um, store):
            """A reduced frame of the same field at height h_um above the nominal surface."""
            t.Set("DP_IMAGE_STORE", store)
            silk.write(t, "AP_WD", (w0 - h_um * 1e-3) * 1e-3)
            silk.write(t, "AP_MAG", mag)
            return np.asarray(sem.grab(t), np.uint8)

        # 1. coarse bottom
        ep.progress("looking for the substrate (9 small frames)")
        hs = np.arange(15.0, -9.01, -3.0)
        e = np.array([float(core._block_energy(small(h, "512 * 384")).mean()) for h in hs])
        hb = core._peak(e, hs)
        log = dict(coarse_bottom_um=hb, coarse_energy=[float(v) for v in e / e.max()])

        # 2. astigmatism
        stig = np.zeros(2)
        M = np.array(cfg["stig"], float)
        steps = []
        stig_shift = (0.0, 0.0)
        if params["correct_astigmatism"]:
            n, dz = 11, cfg["sweep"]
            last = None
            for k in range(int(params["max_stig_steps"]) + 1):
                ep.progress("measuring the astigmatism (%d medium frames)" % n)
                hh = hb + dz * (np.arange(n) - n // 2)[::-1]
                sweep = [small(h, "1024 * 768") for h in hh]
                v, mid = core.astigmatism(sweep, hh)
                if k == 0:                                # kept to measure how far the stigmators move the image
                    j = int(np.argmin(np.abs(hh - mid)))
                    h_ref, f_ref = float(hh[j]), sweep[j]
                del sweep
                steps.append(dict(stig=[float(x) for x in stig], vector_um=[float(x) for x in v], mid_um=float(mid)))
                if last is not None and np.hypot(*(stig - last[0])) > 0.3:      # update the response from what the step did
                    ds, dv = stig - last[0], v - last[1]
                    M2 = M + np.outer(dv - M @ ds, ds) / float(ds @ ds)
                    if abs(np.linalg.det(M2)) > 0.05:
                        M = M2
                        steps[-1]["response"] = [[float(x) for x in r] for r in M]
                hb = float(mid)
                if np.hypot(*v) <= cfg["tol"] or k == int(params["max_stig_steps"]):
                    break
                last = (stig.copy(), v.copy())
                stig = np.clip(stig - np.linalg.solve(M, v), -50, 50)
                silk.write(t, "AP_STIG_X", float(stig[0]))
                silk.write(t, "AP_STIG_Y", float(stig[1]))
                # a stigmator that is not centred moves the image: same height, before and after, full-frame pixels
                blur = lambda f: cv2.GaussianBlur(np.asarray(f, np.float32), (0, 0), 1.5)
                d = core._offset(blur(f_ref), blur(small(h_ref, "1024 * 768")))
                stig_shift = (2 * d[0], 2 * d[1])
                n, dz = 9, cfg["sweep"] * 0.6
            log.update(stig_shift_px=[float(x) for x in stig_shift], stig_steps=steps, residual_um=float(np.hypot(*steps[-1]["vector_um"])))

        # 3. full frames from the bottom upward
        t.Set("DP_IMAGE_STORE", full)
        unit = cfg["step"] / 3
        N = int(round(27.0 / unit))
        heights = hb + unit * np.arange(N, -N - 1, -1)                          # falling height = rising WD
        wd_plan = w0 - heights * 1e-3
        cache, order = {}, []

        class Grid:
            def __getitem__(self, i):
                i = int(i)
                if i not in cache:
                    ep.progress("full frame %d at %+.1f um" % (len(cache) + 1, heights[i]))
                    f, rec = silk.grab(s, float(wd_plan[i]), "InLens")
                    if stage != t.GetStagePosition():
                        raise RuntimeError("the stage moved during the stack")
                    cache[i] = (np.asarray(f, np.uint8), float(rec["wd_mm"]), float(rec["pixel_nm"]))
                    order.append(i)
                return cache[i][0]

        grid = Grid()
        grid[N]                                                                  # the pixel size comes with a frame
        pix_um = cache[N][2] * 1e-3
        out = core.run(grid, wd_plan, pix_um, cfg["dof"], start=N, note=ep.progress, stig_shift=stig_shift, F=3)
        if order[-1] not in out["used"]:                                         # cannot happen with this rule; be sure
            raise RuntimeError("the last frame grabbed is not part of the stack")
        src = out["src"]
        used = np.asarray(out["used"])
        wd_read = np.zeros(len(wd_plan), np.float32)
        for i in cache:
            wd_read[i] = cache[i][1]
        image = np.zeros(src.shape, np.uint8)
        for i in used:
            m = src == i
            image[m] = cache[int(i)][0][m]
        ep.log("bottom_up", frames_full=len(cache), heights_um=[float(heights[i]) for i in order],
               bottom_um=float(heights[out["bottom"]]), balls=out["n_balls"], large_balls=out["n_big"],
               top_um=out["top_um"], shift_px_per_um=out["shift_px_per_um"], shift_px=out["shift_px"], extra_frames=out["extra_frames"], pixel_um=pix_um,
               stig=[silk.read(t, k) for k in ("AP_STIG_X", "AP_STIG_Y")], **log)
        return {"image": image, "focus_wd_mm": wd_read[src], "height_um": out["height_um"].astype(np.float32)}


SOLVER = S2BottomUp()
