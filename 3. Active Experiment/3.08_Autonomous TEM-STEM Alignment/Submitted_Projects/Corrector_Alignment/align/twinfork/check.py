# Checks the fork against our own simulators (offline; reveal() only reads the truth for this check):
# (1) sourceSize 0.05 A gives the original twin's Ronchigram; (2) 2 A matches ronchsim averaged over the same
# 16 fixed source samples; (3) a small scan4d matches the same frames from ronchsim with the film rolled.
import sys, time
sys.path.insert(0, "align")
import numpy as np, ronchsim as R
import twinfork as F


def truth(mis):
    def pol(v, n):
        return float(np.hypot(*v)), float(np.degrees(np.arctan2(v[1], v[0])) / n % (360 / n))
    ab = {"C1": mis["df"], "C3": mis["C3"]}
    for k, n in (("A1", 2), ("B2", 1), ("A2", 3), ("A3", 4)):
        ab[k], ab[k + "a"] = pol(mis[k], n)
    return ab


def samples(src):
    g = R.mulberry32(2718); out = []
    sd = src / 2.355
    for _ in range(16):
        u1, u2 = next(g), next(g)
        r = np.sqrt(-2 * np.log(1 - u1)); t = 2 * np.pi * u2
        out.append((sd * r * np.cos(t), sd * r * np.sin(t)))
    return out


def ronch_shifted(ab, x0, y0, phase):
    """ronchsim with the probe moved to (x0, y0) A: the film moved by (-x0, -y0), by Fourier shift."""
    ap, dx = R.geometry(45)
    f = np.fft.fftfreq(R.N, dx); kx, ky = np.meshgrid(f, f)
    F_ = np.fft.fft2(np.exp(1j * phase)) * np.exp(2j * np.pi * (kx * x0 + ky * y0))
    obj = np.fft.ifft2(F_)
    # ronchsim takes a phase; pass the complex object's angle (|obj| stays ~1 for a smooth shift)
    return R.ronch(ab, phase=np.angle(obj))


m = F.connect()
m.set(kV=200)
m.challenge("corrector-ronch", seed=1)
rv = m.reveal(); ab = truth(rv["hidden"]["mis"] if "hidden" in rv else rv["mis"])
ap, dx = R.geometry(45); film = R.film(dx)
prof = m.profile()
for src in (0.05, 2.0):
    m.set_profile(dict(prof, sourceSize=src))
    t = time.time(); img = m.acquire().image; dt = time.time() - t
    ref = R.ronch(ab, phase=film) if src < 0.1 else np.mean([ronch_shifted(ab, x, y, film) for x, y in samples(src)], 0)
    print(f"sourceSize {src}: fork vs ronchsim corr {np.corrcoef(img.ravel(), ref.ravel())[0, 1]:.5f}  acquire {dt:.1f} s", flush=True)
m.set_profile(dict(prof, sourceSize=0.05))
t = time.time(); d4, stepA = F.scan4d(m, ns=3, step=2, bin=8); dt = time.time() - t
ref = np.array([[R.ronch(ab, phase=np.roll(film, (-2 * i, -2 * j), (0, 1))).reshape(32, 8, 32, 8).sum((1, 3)) for j in range(3)] for i in range(3)])
print(f"scan4d 3x3: step {stepA:.3f} A, corr vs ronchsim {np.corrcoef(d4.ravel(), ref.ravel())[0, 1]:.5f}, {dt / 9:.2f} s per frame", flush=True)
m.end_challenge()
