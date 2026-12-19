"""Apply TrustField to your own object/reference holograms (2D TIFF or frame stack).
Usage: python run_experimental.py object.tif reference.tif
Single pairs give shot-noise uncertainty only (no drift test). Diagnostic, not validated on real data."""
import sys, numpy as np, tifffile, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import trustfield as tf

def load(p):
    a = tifffile.imread(p).astype(float); a = a[None] if a.ndim == 2 else a
    s = min(a.shape[1:]); y, x = (a.shape[1]-s)//2, (a.shape[2]-s)//2
    return a[:, y:y+s, x:x+s]

def setup(s):
    tf.N = s; tf.Y, tf.X = np.mgrid[0:s, 0:s].astype(float)
    tf.FY, tf.FX = np.meshgrid(np.fft.fftfreq(s), np.fft.fftfreq(s), indexing="ij")

obj, ref = load(sys.argv[1]), load(sys.argv[2])
assert obj.shape[1:] == ref.shape[1:], "object and reference must have equal size"
setup(obj.shape[1])
fc = tf.find_carrier(ref[0])
tf.RADIUS = min(tf.RADIUS, 0.4 * float(np.hypot(*fc)))
co, vo = tf.sideband(obj, fc); cr, vr = tf.sideband(ref, fc)
n = min(len(obj), len(ref))
wave, sig, chi = tf.reconstruct(co, vo, cr, vr, n)
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, im, c, t in zip(ax, [obj[0], np.angle(wave), sig], ["gray", "twilight_shifted", "magma"],
                       ["hologram", "wrapped phase (rad)", "phase sigma, shot noise (rad)"]):
    fig.colorbar(a.imshow(im, cmap=c, vmax=1 if c == "magma" else None), ax=a, fraction=.046)
    a.set_title(t); a.axis("off")
fig.tight_layout(); fig.savefig("experimental_overlay.png", dpi=180)
print(f"carrier={fc}, pairs={n}, median sigma={np.median(sig):.3f} rad, inconsistency={chi:.2f}")
