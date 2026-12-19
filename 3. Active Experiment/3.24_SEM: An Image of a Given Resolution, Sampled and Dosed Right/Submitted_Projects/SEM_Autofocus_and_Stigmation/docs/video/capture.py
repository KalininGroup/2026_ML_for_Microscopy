"""Record one rose_adaptive run on the harness for the video: frames, spectra, likelihood, plan.

    python docs/video/capture.py <out.npz> [task] [seed]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "MLM3_Challenges"))

from mlm3.sem import open_session                                      # noqa: E402
from mlm3.sem.score import score_s1                                    # noqa: E402
from sem_s1.analytical import model                                    # noqa: E402
from sem_s1.scope import Scope                                         # noqa: E402
from sem_s1.solvers import rose_adaptive                               # noqa: E402

out, task, seed = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "S1-a"), int(sys.argv[3]) if len(sys.argv) > 3 else 0
s = open_session(task, seed=seed, prefer="harness")
twin = s.twin
rec = dict(frames=[], wd=[], mag=[], fits=[])
log, quiet = [], [False]          # every SmartSEM call: instrument clock, call, argument, twin's answer


def logged(name):
    f = getattr(twin, name)

    def call(*a):
        r = f(*a)
        if not quiet[0]:
            arg = a[0] if name != "Grab" else "%dx%d frame" % (a[2], a[3])
            val = a[1] if name == "Set" else None
            out = r[1] if name == "Get" and isinstance(r, (tuple, list)) else r
            log.append(dict(t=round(s.clock_s, 4), call=name, arg=str(arg),
                            value=None if val is None else str(val), out=str(out)))
        return r
    return call


for _n in ("Get", "Set", "Execute", "Grab"):
    setattr(twin, _n, logged(_n))

grab0 = Scope.grab


def grab(self):
    im = grab0(self)
    rec["frames"].append(im.astype(np.float32))
    quiet[0] = True
    rec["wd"].append(self.get("AP_WD"))
    rec["mag"].append(self.get("AP_MAG"))
    quiet[0] = False
    return im


fit0 = rose_adaptive.fit


def fit(fr, *a, **k):
    r = fit0(fr, *a, **k)
    rec["fits"].append(dict(fr=fr, res=r, args=a, kw=k))
    return r


Scope.grab = grab
rose_adaptive.fit = fit
info = rose_adaptive.solve(twin, task)
quiet[0] = True
score = score_s1(s, task)

# likelihood landscape of the fine fit (second fit call): defocus profile and astigmatism map
fine = rec["fits"][1]
fr, (w, ax, ay) = fine["fr"], fine["res"][0]
s0 = 0.6 * fr.px
zs = w + np.linspace(-1.0e-6, 1.0e-6, 81)
cost_z = np.array([fr.cost(z, ax, ay, s0) for z in zs])
ag = np.linspace(-1.0e-6, 1.0e-6, 41)
cost_a = np.array([[fr.cost(w, a1, a2, s0) for a1 in ag] for a2 in ag])
P0 = np.array(fr.P)
H = np.array([model.otf2(fr.k, fr.phi, wd - w, ax, ay, fr.alpha, s0) for wd in fr.w])

np.savez_compressed(out, frames=np.array(rec["frames"][:4]), final=rec["frames"][-1], wd=np.array(rec["wd"]),
                    mag=np.array(rec["mag"]), zs=zs, cost_z=cost_z, ag=ag, cost_a=cost_a, P=P0, H=H,
                    k=fr.k, phi=fr.phi, fit=np.array([w, ax, ay]), focus_wd=np.array(fr.w),
                    info=str(info), score=str(score), task=task, seed=seed, log=json.dumps(log))
print(info)
print({k: score[k] for k in ("passed", "resolution_nm", "pixel_nm", "cnr", "time_s", "score")})

# Stigmation before/after at the final pixel size, on a seed with large astigmatism (S1-a seed 93).
s2 = open_session("S1-a", seed=93, prefer="harness")
from sem_s1.profile import load_instrument, load_tasks                 # noqa: E402
tool, T = load_instrument(), load_tasks()["S1-a"]
sc = Scope(s2.twin, tool)
sc.set("DP_IMAGE_STORE", tool["focus_store"])
sc.scan_rate(tool["focus_scan_rate"])
alpha = sc.alpha(15.0)
Scope.grab, rose_adaptive.fit = grab0, fit0
wc, _, _ = rose_adaptive.coarse_focus(sc, T, alpha)
wf, astig, _, _ = rose_adaptive.fine_focus(sc, T, alpha, wc)
sc.set_wd(wf)
sc.set_pixel(1.0e-9, tool["focus_width_px"])
sc.scan_rate(3)
before = grab0(sc).astype(np.float32)
sc.add_stigmation(astig)
after = grab0(sc).astype(np.float32)
np.savez_compressed(out.replace(".npz", "_stig.npz"), before=before, after=after, astig=np.array(astig))
print("stig demo |A1| = %.2f um" % (np.hypot(*astig) * 1e6))
