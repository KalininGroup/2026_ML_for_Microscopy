"""Build page/afm_twin.html (single offline file). Surface and tapping maps come from the Python twin. SIMULATED."""
import sys, os, json, base64, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, ".."))
import numpy as np
from afm_twin import Sample, Tip, Material, Cantilever, Tapping, Instrument, scan
NX, NY = 64, 64
def page_sample():
    s = Sample.particles(seed=7, size_nm=500.0, n=26, r_range=(10, 26), roughness=0.3)
    n = s.h.shape[0]; X = (np.arange(n)*s.ds-s.pad)[None, :]*np.ones((n, 1))
    s.h = (s.h+np.where(X < 100.0, 5.0, 0.0)).astype(np.float32).astype(float)    # float32-rounded: identical array in JS and Python
    return s
def build(out_html, with_tapping=True):
    s = page_sample(); n = s.h.shape[0]
    b64 = base64.b64encode(s.h.astype("<f4").tobytes()).decode()
    meta = dict(n=n, ds=s.ds, pad=s.pad, L=s.L)
    CH = ["z_tr", "z_rt", "a_tr", "a_rt", "p_tr", "f_tr", "f_rt"]
    tap = dict(ratios=[0.9, 0.8, 0.65, 0.5], speeds=[1000, 4000], maps={}, L=s.L, channels=CH)
    if with_tapping:
        q = Instrument(noise=0.0, z_noise=0.0)
        for ri, ratio in enumerate(tap["ratios"]):
            for vi, v in enumerate(tap["speeds"]):
                t0 = time.time(); r = scan(s, Tip(10.0), Material(1.0), Tapping(ratio, float(v), 1500.0, nx=NX, ny=NY), q)
                d = dict(z_tr=r.height_trace, z_rt=r.height_retrace, a_tr=r.amplitude_trace, a_rt=r.amplitude_retrace, p_tr=np.degrees(r.phase_trace), f_tr=r.force_peak_trace, f_rt=r.force_peak_retrace)
                buf = []; off = []; sc = []
                for ch in CH:
                    x = d[ch].ravel(); lo, hi = float(x.min()), float(x.max()); scale = (hi-lo)/65535.0 if hi > lo else 1.0
                    buf.append(np.round((x-lo)/scale).astype("<u2")); off.append(lo); sc.append(scale)
                tap["maps"]["%d_%d" % (ri, vi)] = dict(b64=base64.b64encode(np.concatenate(buf).tobytes()).decode(), off=off, scale=sc, fmax=float(r.peak_force), height_error=float(r.height_error_rms()))
                print("tapping map", ri, vi, round(time.time()-t0, 1), "s", flush=True)
    t = open(os.path.join(H, "template.html")).read(); phys = open(os.path.join(H, "physics.js")).read()
    t = t.replace("{{PHYSICS}}", phys).replace("{{SURFACE_B64}}", b64).replace("{{SURFACE_META}}", json.dumps(meta)).replace("{{TAP_JSON}}", json.dumps(tap, separators=(",", ":")))
    open(out_html, "w").write(t)
    print("wrote", out_html, round(len(t)/1e6, 2), "MB")
if __name__ == "__main__":
    outs = [a for a in sys.argv[1:] if not a.startswith("--")]
    build(outs[0] if outs else os.path.join(H, "afm_twin.html"), with_tapping="--no-tapping" not in sys.argv)
