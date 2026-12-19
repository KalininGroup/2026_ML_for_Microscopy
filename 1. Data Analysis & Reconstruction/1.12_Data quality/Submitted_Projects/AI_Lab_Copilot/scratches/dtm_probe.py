"""Probe the DTMicroscope AFM twin: data, artefact semantics, speed. Run under `conda run -n microhack`."""
import sys, time, threading, glob, os
import numpy as np

DATA_DIR = sys.argv[1]
OUT_DIR = sys.argv[2]
DSET = os.path.join(DATA_DIR, "dset_spm1.h5")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from DTMicroscope.base.afm import AFM_Microscope
from DTMicroscope.base.afm_artefacts import scanning, real_tip, tip_doubling, real_PI, PI_trace, resample_trace


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------------------------------------------------------------- 1. data, no server
print("=== 1. dataset, loaded in-process (no server)")
t = time.perf_counter()
m = AFM_Microscope(data_path=DSET)
m.setup_microscope(data_source="Compound_Dataset_1")
print(f"load {time.perf_counter() - t:.2f} s")
for k, v in m.get_dataset_info():
    print(" ", k, v)
print("scan_ar", m.scan_ar.shape, m.scan_ar.dtype)
print(f"extent x {m.x_min:.3e}..{m.x_max:.3e} m, y {m.y_min:.3e}..{m.y_max:.3e} m")
clean = m.get_scan(channels=["HeightRetrace"])[0].astype(np.float64)
px = (m.x_max - m.x_min) / (clean.shape[0] - 1)
print(f"height: shape {clean.shape}, ptp {np.ptp(clean) * 1e9:.1f} nm, std {clean.std() * 1e9:.1f} nm, pixel {px * 1e9:.1f} nm")
for k in m._im_ind:
    a = m.scan_ar[list(m._im_ind).index(k)]
    print(f"  {k:20s} min {a.min(): .3e} max {a.max(): .3e}")

# ---------------------------------------------------------------- 2. tip semantics
print("\n=== 2. tip models")
k_sharp = real_tip(r_tip=0.05)
print("real_tip kernel", k_sharp.shape, "peak", k_sharp.max(), "min", f"{k_sharp.min():.2e}")
scanning(clean, k_sharp)  # JIT warm-up
for r in (0.02, 0.05, 0.2, 0.6):
    out = scanning(clean, real_tip(r_tip=r))
    d = out - clean
    print(f"r_tip {r:4.2f}: RMSE {rmse(out, clean) * 1e9:6.2f} nm, mean offset {d.mean() * 1e9:6.2f} nm, min diff {d.min() * 1e9:6.2f} nm (>=0 means pure dilation)")

# off-centre apex: is it a pure shift?
out_c = scanning(clean, real_tip(r_tip=0.05, center=[0.5, 0.5]))
for c in ([0.9, 0.5], [0.5, 0.1]):
    out = scanning(clean, real_tip(r_tip=0.05, center=c))
    best = None
    for dy in range(-13, 14):
        for dx in range(-13, 14):
            sh = np.roll(np.roll(out_c, dy, 0), dx, 1)
            e = rmse(sh[13:-13, 13:-13], out[13:-13, 13:-13])
            if best is None or e < best[0]:
                best = (e, dy, dx)
    print(f"center {c}: best match to centred result is a shift of (axis0 {best[1]} px, axis1 {best[2]} px), residual {best[0] * 1e9:.3f} nm; RMSE vs clean {rmse(out, clean) * 1e9:.1f} nm")

# double tip: how much of the RMSE is a constant z offset?
print("-- tip_doubling")
cases = {
    "equal [1,1]": dict(r_tip=[0.05, 0.05], center=[[0.2, 0.5], [0.8, 0.5]], length_coef=[1, 1]),
    "short 2nd [1,0.3]": dict(r_tip=[0.05, 0.05], center=[[0.2, 0.5], [0.8, 0.5]], length_coef=[1, 0.3]),
    "close pair": dict(r_tip=[0.05, 0.05], center=[[0.45, 0.5], [0.55, 0.5]], length_coef=[1, 1]),
}
dbl_imgs = {}
for name, kw in cases.items():
    k = tip_doubling(**kw)
    out = scanning(clean, k)
    dbl_imgs[name] = out
    d = out - clean
    inner = d[13:-13, 13:-13]
    print(f"{name:18s}: kernel peak {k.max():.3f} | RMSE {rmse(out, clean) * 1e9:6.2f} nm | mean offset {d.mean() * 1e9:7.2f} nm"
          f" = {d.mean() / np.ptp(clean):+.3f} x ptp | RMSE after removing mean {d.std() * 1e9:5.2f} nm | interior only {inner.std() * 1e9:5.2f} nm")

# z-range normalisation: one outlier pixel changes the effective tip
spike = clean.copy()
spike[5, 5] = clean.max() + np.ptp(clean)  # doubles the z range
a = scanning(clean, real_tip(r_tip=0.2))
b = scanning(spike, real_tip(r_tip=0.2))
roi = np.s_[60:, 60:]
print(f"-- z normalisation: same tip (r 0.2), image with one spike that doubles ptp: "
      f"RMSE vs clean in far region {rmse(a[roi], clean[roi]) * 1e9:.2f} nm -> {rmse(b[roi], clean[roi]) * 1e9:.2f} nm")
# affine invariance
c2 = scanning(clean * 7 + 3e-6, real_tip(r_tip=0.2))
print(f"-- affine z (x7, +3 um): output equals 7*out+3um? max abs dev {np.abs(c2 - (a * 7 + 3e-6)).max():.2e} m")

# ---------------------------------------------------------------- 3. PID semantics
print("\n=== 3. real_PID")
for I in (1, 3, 10, 30, 50):
    for dz in (0.0, 5e-9):
        t = time.perf_counter()
        out = real_PI(clean, I=I, dz=dz)
        el = time.perf_counter() - t
        d = out - clean
        print(f"I {I:3d} dz {dz * 1e9:3.0f} nm: RMSE {rmse(out, clean) * 1e9:6.2f} nm | mean {d.mean() * 1e9:6.2f} | min {d.min() * 1e9:7.2f} | max {d.max() * 1e9:7.2f} nm | {el:5.2f} s")
pid3 = real_PI(clean, I=3, dz=5e-9)
# where does the error sit: uphill or downhill along the fast axis (axis 0)?
g = np.gradient(clean, axis=0)
d = pid3 - clean - 5e-9
print(f"I=3: mean |err| on downhill px {np.abs(d[g < 0]).mean() * 1e9:.2f} nm, on uphill px {np.abs(d[g > 0]).mean() * 1e9:.2f} nm (fast axis = array axis 0)")
print("samples per line", 2000 / 0.5, "-> per pixel", 2000 / 0.5 / clean.shape[0])
# resampling alone
row = clean[:, 100]
up = resample_trace(row, 0.5, 2000)
back = resample_trace(up, 0.5, len(row) * 0.5)
print(f"FFT resample up+down alone: max dev {np.abs(back - row).max() * 1e9:.3f} nm; upsampled overshoot beyond row range {max(up.max() - row.max(), row.min() - up.min()) * 1e9:.3f} nm")

# ---------------------------------------------------------------- 4. speed
print("\n=== 4. speed (256x256)")
k = real_tip(r_tip=0.2)
t = time.perf_counter()
for _ in range(50):
    scanning(clean, k)
t_tip = (time.perf_counter() - t) / 50
t = time.perf_counter()
real_PI(clean, I=10, dz=5e-9)
t_pid = time.perf_counter() - t
print(f"scanning (tip, numba): {t_tip * 1e3:.2f} ms/img -> {1 / t_tip:.0f} img/s")
print(f"real_PI (python loop): {t_pid:.2f} s/img -> {3600 / t_pid:.0f} img/h")

# faithful numba port of PI_trace (same maths: rolling window of the last `length` errors)
import numba


@numba.njit(cache=False)
def pi_trace_fast(trace, P, I, length, dz):
    n = trace.shape[0]
    out = np.zeros(n)
    out[0] = trace[0]
    buf = np.zeros(length)
    s = 0.0
    pos = 0
    for i in range(n - 1):
        z = out[i] - trace[i] - dz
        s += z - buf[pos]
        buf[pos] = z
        pos = (pos + 1) % length
        v = out[i] - P * z - I / 1e4 * s
        out[i + 1] = trace[i + 1] if trace[i + 1] > v else v
    return out


def real_pi_fast(scan, I=10, P=0, buffer_length=40, dz=0.0, scan_rate=0.5, sample_rate=2000):
    from scipy.signal import resample
    npts = int(sample_rate / scan_rate)
    up = resample(scan, npts, axis=0)          # all lines at once; fast axis = axis 0
    out = np.empty_like(up)
    for j in range(up.shape[1]):
        out[:, j] = pi_trace_fast(np.ascontiguousarray(up[:, j]), P, I, buffer_length, dz)
    return resample(out, scan.shape[0], axis=0)


real_pi_fast(clean[:, :2], I=10, dz=5e-9)
ref = real_PI(clean, I=10, dz=5e-9)
t = time.perf_counter()
for _ in range(10):
    fast = real_pi_fast(clean, I=10, dz=5e-9)
t_fast = (time.perf_counter() - t) / 10
print(f"numba port of PI: {t_fast * 1e3:.1f} ms/img -> {1 / t_fast:.0f} img/s; max dev vs original {np.abs(fast - ref).max():.2e} m (ptp {np.ptp(clean):.2e})")

# server round trip, server in a thread of this process
import Pyro5.api
from DTMicroscope.server.server_afm import MicroscopeServer

daemon = Pyro5.api.Daemon(port=9092)
daemon.register(MicroscopeServer, objectId="microscope.server")
th = threading.Thread(target=daemon.requestLoop, daemon=True)
th.start()
try:
    mic = Pyro5.api.Proxy("PYRO:microscope.server@localhost:9092")
    mic.initialize_microscope("AFM", data_path=DSET)
    mic.setup_microscope(data_source="Compound_Dataset_1")
    t = time.perf_counter()
    for _ in range(10):
        a, shape, dt = mic.get_scan(channels=["HeightRetrace"])
        img = np.array(a, dtype=dt).reshape(shape)[0]
    t_rt = (time.perf_counter() - t) / 10
    print(f"Pyro round trip, clean get_scan: {t_rt * 1e3:.0f} ms/img; identical to in-process: {np.array_equal(img, m.get_scan(channels=['HeightRetrace'])[0])}")
    t = time.perf_counter()
    for _ in range(10):
        a, shape, dt = mic.get_scan(channels=["HeightRetrace"], modification=[{"effect": "real_tip", "kwargs": {"r_tip": 0.2}}])
    print(f"Pyro round trip, real_tip get_scan: {(time.perf_counter() - t) / 10 * 1e3:.0f} ms/img")
    # second effect in the list ignored?
    a1, s1, d1 = mic.get_scan(channels=["HeightRetrace"], modification=[{"effect": "real_tip", "kwargs": {"r_tip": 0.2}}, {"effect": "real_PID", "kwargs": {"I": 1}}])
    print("stacked [real_tip, real_PID] via server == real_tip alone:", a1 == a)
finally:
    daemon.shutdown()

# ---------------------------------------------------------------- 5. other AFM files
print("\n=== 5. other AFM files in the repo (data/AFM)")
import SciFiReaders as sr
import sidpy as sd
for f in sorted(glob.glob(os.path.join(DATA_DIR, "AFM", "*.h5"))):
    try:
        ds = sr.NSIDReader(f).read()
        items = ds.items() if isinstance(ds, dict) else enumerate(ds)
        desc = []
        for key, v in items:
            desc.append(f"{v.quantity or key}:{v.data_type.name}{tuple(v.shape)}")
        print(f"{os.path.basename(f):24s} {len(desc)} sets | " + "; ".join(desc[:8]) + (" ..." if len(desc) > 8 else ""))
    except Exception as e:  # noqa
        print(f"{os.path.basename(f):24s} FAILED {type(e).__name__}: {e}")

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(2, 5, figsize=(20, 8))
panels = {
    "clean": clean,
    "real_tip r=0.2": scanning(clean, real_tip(r_tip=0.2)),
    "tip_doubling equal": dbl_imgs["equal [1,1]"],
    "real_PID I=3 dz=5nm": pid3,
    "real_PID I=50 dz=5nm": real_PI(clean, I=50, dz=5e-9),
}
for j, (name, im) in enumerate(panels.items()):
    ax[0, j].imshow(im.T * 1e9, origin="lower", cmap="cividis")
    ax[0, j].set_title(name)
    d = (im - clean) * 1e9
    lim = np.percentile(np.abs(d - d.mean()), 99) or 1
    h = ax[1, j].imshow((d - d.mean()).T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[1, j].set_title(f"diff - mean (mean {d.mean():.1f} nm, std {d.std():.1f} nm)")
    fig.colorbar(h, ax=ax[1, j], shrink=0.7)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "twin_probe.png"), dpi=70)
print("\nfigure saved")
