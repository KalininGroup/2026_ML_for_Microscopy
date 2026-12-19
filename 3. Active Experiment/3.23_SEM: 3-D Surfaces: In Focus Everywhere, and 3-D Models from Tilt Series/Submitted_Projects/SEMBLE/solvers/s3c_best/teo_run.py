"""Runs one of Teodora's per-task S3 pipelines inside the app (the same file is in each of her four solver folders).

Her scripts were made for the in-process harness: acquire.py opened its own session and saved frames to code/data/,
roma_all.py matched every neighbouring-tilt pair, then fuse_roma.py / spheres.py / fill.py built the model. Here:

- acquire(): her acquire.py, on the app's session (ep.session), without the practice-only height readout;
- Matcher: her roma_all.py settings (RoMa outdoor, coarse 420, full 384 x 512, 40000 samples, threshold sampling).
  Each pair is matched in a background thread as soon as its two views exist, so matching overlaps the stage
  moves; the matches are the same as matching afterwards;
- run(): her model scripts, unchanged apart from the PLY writer, as separate processes with her arguments and
  environment variables from run_best.py. Her scripts take the data folder name relative to code/data/; an
  absolute path in ep.workdir works the same way.
"""
import json, os, queue, subprocess, sys, threading
from pathlib import Path
import numpy as np


def acquire(ep, out, tilts, rots, scanrate, focus_passes, on_view=None):
    """Her acquire.py. focus_passes: ((half_um, n), ...) coarse-to-fine WD search at 0 deg; S3-b used one pass."""
    from PIL import Image
    from scipy.ndimage import laplace, uniform_filter
    from mlm3.sem import grab, set_kv, image_angle_deg
    from mlm3.sem.score import S3_TASKS
    s = ep.session
    twin, T = s.twin, S3_TASKS[s.task]
    field_um = 1.3 * T["roi_um"]
    set_kv(twin, 5.0)
    twin.Set("DP_DETECTOR_TYPE", "InLens")
    twin.Set("DP_IMAGE_STORE", "512 * 384")
    twin.Set("AP_MAG", 1003.4e-3 / (field_um * 1e-6))
    twin.Execute("CMD_SCANRATE%d" % scanrate)
    px_um = float(twin.Get("AP_PIXEL_SIZE", 0)[1]) * 1e6
    angle = image_angle_deg(twin)

    def sharp(im):
        f = uniform_filter(im.astype(float), 2)
        return float(np.mean(laplace(f) ** 2) / (f.mean() + 1))

    progress = getattr(ep, "progress", None)
    if progress:
        progress("focus search at 0 deg")
    twin.Execute("CMD_SCANRATE5")                    # fast scan for the focus search
    s.goto_region(0)
    wd0 = float(twin.Get("AP_WD", 0)[1])
    centre = 0.0
    for half_um, n in focus_passes:
        d_um = centre + np.linspace(-half_um, half_um, n)
        sh = []
        for d in d_um:
            twin.Set("AP_WD", wd0 + d * 1e-6)
            sh.append(sharp(grab(twin)))
        k = int(np.clip(np.argmax(sh), 1, len(sh) - 2))
        a, b, c = sh[k - 1], sh[k], sh[k + 1]
        step = 0.5 * (a - c) / (a - 2 * b + c)
        if len(focus_passes) > 1:                    # her multi-pass rule clips the parabola step, her S3-b one does not
            step = np.clip(step, -1, 1)
        centre = float(d_um[k] + step * (d_um[1] - d_um[0]))
    corr = centre * 1e-6

    twin.Execute("CMD_SCANRATE%d" % scanrate)        # the low-noise rate for the series
    meta = dict(task=s.task, seed=s.seed, backend=getattr(s, "backend", None), scanrate=scanrate, kv=5.0,
                detector="InLens", store="512 * 384", field_um=field_um, pixel_um=px_um, image_angle_deg=angle,
                roi_um=list(s.roi_um), pivot_mm=list(s.pivot_mm()), focus_corr_m=corr, tau_nm=T["tau_nm"],
                roi_size_um=T["roi_um"], frames=[])
    out.mkdir(parents=True, exist_ok=True)
    n_views = len(tilts) * len(rots)
    for i, tilt in enumerate(tilts):
        for rot in rots:
            if progress:
                progress("view %d of %d: tilt %g, rotation %g" % (len(meta["frames"]) + 1, n_views, tilt, rot),
                         planned_frames=n_views)
            rise = s.goto_region(tilt, rot, wd_correction_m=corr)
            img = grab(twin)
            _, x, y, z, t_, r_, m_ = twin.GetStagePosition()
            wd = float(twin.Get("AP_WD", 0)[1])
            name = "t%02d_r%03d" % (tilt, rot)
            Image.fromarray(img).save(out / (name + ".png"))
            np.save(out / (name + ".npy"), img)
            meta["frames"].append(dict(name=name, tilt_deg=tilt, rot_deg=rot, stage_x_mm=x * 1e3, stage_y_mm=y * 1e3,
                                       stage_z_mm=z * 1e3, stage_t_deg=t_, stage_r_deg=r_, wd_mm=wd * 1e3,
                                       rise_um=rise, pixel_um=float(twin.Get("AP_PIXEL_SIZE", 0)[1]) * 1e6,
                                       image_angle_deg=image_angle_deg(twin), clock_s=s.clock_s))
            if on_view and i:
                on_view("t%02d_r%03d" % (tilts[i - 1], rot), name)   # this view and the one a tilt step lower
    meta["total_clock_s"] = s.clock_s
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    return meta


class Matcher:
    """Her roma_all.py in a background thread: put (a, b) pairs, then finish(). Errors are re-raised by finish()."""

    def __init__(self, data):
        self.data, self.jobs, self.error = Path(data), queue.Queue(), None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def put(self, a, b):
        self.jobs.put((a, b))

    def finish(self):
        self.jobs.put(None)
        self.thread.join()
        if self.error is not None:
            raise RuntimeError("RoMa matching failed: %r" % self.error) from self.error

    def _run(self):
        try:
            self._loop()
        except BaseException as e:
            self.error = e

    def _loop(self):
        import torch
        from PIL import Image
        from romatch import roma_outdoor
        try:                                         # compiled CUDA correlation if installed, else RoMa's torch one
            import local_corr  # noqa: F401
            custom = True
        except ImportError:
            custom = False
        torch.set_num_threads(os.cpu_count())
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = roma_outdoor(device=dev, coarse_res=420, upsample_res=(384, 512), use_custom_corr=custom)
        model.sample_mode = "threshold"              # her setting: skips the O(N^2) KDE balancing
        out = self.data / "roma"
        out.mkdir(parents=True, exist_ok=True)
        while True:
            job = self.jobs.get()
            if job is None:
                return
            a, b = job
            with torch.inference_mode():             # her images are saved grey; RoMa reads them as RGB
                pa, pb = self.data / (a + ".rgb.png"), self.data / (b + ".rgb.png")
                for n, p in ((a, pa), (b, pb)):
                    if not p.is_file():
                        im = np.load(self.data / (n + ".npy"))
                        Image.fromarray(np.stack([im] * 3, -1)).save(p)
                warp, cert = model.match(str(pa), str(pb), device=dev)
                matches, c = model.sample(warp, cert, num=40000)
                pA, pB = model.to_pixel_coordinates(matches, 384, 512, 384, 512)
            np.savez_compressed(out / ("%s__%s.npz" % (a, b)), pA=pA.cpu().numpy().astype(np.float32),
                                pB=pB.cpu().numpy().astype(np.float32), c=c.cpu().numpy().astype(np.float32))


def run(here, script, *args, env=None):
    """One of her model scripts, as she ran it from run_best.py (her folder on the path, her environment variables)."""
    e = dict(os.environ, **(env or {}))
    e["PYTHONPATH"] = os.pathsep.join([str(here), str(Path(here).parent)] + [p for p in sys.path if p])
    r = subprocess.run([sys.executable, str(Path(here) / script), *map(str, args)], cwd=str(here), env=e,
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("%s failed:\n%s" % (script, (r.stdout + r.stderr)[-3000:]))
    return r.stdout


def parse_angles(text, what):
    vals = [float(x) for x in str(text).split(",") if x.strip()]
    if len(vals) < 2:
        raise ValueError("%s: give at least two angles, e.g. 0,10,20,30,40,50,60" % what)
    return [int(v) if v == int(v) else v for v in vals]
