"""Numpy replica of TEM-view's Ronchigram (js/techniques.js Ronch.compute) for the corrector-ronch task."""
import numpy as np

N, W = 512, 256
LAM = 0.02507942208287545  # Å at 200 kV
AP = 0.045
TH_MAX = max(0.065, AP * 1.25)
DX = LAM / (2 * TH_MAX)
THD = AP * 1.08


def mulberry32_vec(seed, count):
    # state after k calls: a_k = seed + k*0x6d2b79f5 (mod 2^32); output depends only on a_k
    k = np.arange(1, count + 1, dtype=np.uint64)
    a = ((np.uint64(seed) + k * np.uint64(0x6D2B79F5)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    def imul(x, y):
        return (x.astype(np.uint64) * y.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    t = imul(a ^ (a >> np.uint32(15)), np.uint32(1) | a)
    t = (t + imul(t ^ (t >> np.uint32(7)), np.uint32(61) | t)) ^ t
    return ((t ^ (t >> np.uint32(14))).astype(np.float64)) / 4294967296.0


def film(seed=99, rms=0.45, n=N, dx=DX):
    a = (mulberry32_vec(seed, n * n) - 0.5).astype(np.float32).reshape(n, n).astype(np.float64)
    s = 0.75 / dx
    R = int(np.ceil(3 * s))
    i = np.arange(-R, R + 1)
    k = np.exp(-0.5 * i * i / (s * s)); k /= k.sum()
    t = sum(np.roll(a, -ii, axis=1) * kk for ii, kk in zip(i, k)).astype(np.float32).astype(np.float64)
    a = sum(np.roll(t, -ii, axis=0) * kk for ii, kk in zip(i, k)).astype(np.float32).astype(np.float64)
    a -= a.mean()
    a *= rms / np.sqrt((a * a).mean())
    return a.astype(np.float32)


_f = np.fft.fftfreq(N, d=DX)
KX, KY = np.meshgrid(_f, _f)
K = np.hypot(KX, KY)
APW = np.clip((AP / LAM - K) * N * DX + 0.5, 0, 1)
TH = LAM * K
PH = np.arctan2(KY, KX)
# output sampling grid (bilinear, pixel units of the far-field array)
_t = ((np.arange(W) + 0.5) / W * 2 - 1) * THD
TX, TY = np.meshgrid(_t, _t)
INSIDE = np.hypot(TX, TY) <= AP
FX, FY = TX / LAM * N * DX, TY / LAM * N * DX


def chi(c, th=TH, ph=PH):
    """c: dict of true aberrations as cartesian vectors in Å: C1, C3, A1=(x,y) (2-fold), B2, A2, A3."""
    t2 = th * th
    v = 0.5 * t2 * (c["C1"] + c["A1"][0] * np.cos(2 * ph) + c["A1"][1] * np.sin(2 * ph))
    v = v + th * t2 / 3 * (c["A2"][0] * np.cos(3 * ph) + c["A2"][1] * np.sin(3 * ph) + 3 * (c["B2"][0] * np.cos(ph) + c["B2"][1] * np.sin(ph)))
    v = v + 0.25 * t2 * t2 * (c["C3"] + c["A3"][0] * np.cos(4 * ph) + c["A3"][1] * np.sin(4 * ph))
    return 2 * np.pi / LAM * v


def sample(I):
    x0, y0 = np.floor(FX).astype(int), np.floor(FY).astype(int)
    ax, ay = FX - x0, FY - y0
    g = lambda x, y: I[y % N, x % N]
    out = (g(x0, y0) * (1 - ax) + g(x0 + 1, y0) * ax) * (1 - ay) + (g(x0, y0 + 1) * (1 - ax) + g(x0 + 1, y0 + 1) * ax) * ay
    return np.where(INSIDE, out, 0.0).astype(np.float32)


def ronch(c, phi):
    psi = np.fft.ifft2(APW * np.exp(-1j * chi(c)))
    far = np.fft.fft2(psi * np.exp(1j * phi))
    return sample(np.abs(far) ** 2)


def true_from(mis, knob):
    """mis: reveal()['hidden']['mis'] style (nm, µm, vectors at n*angle). knob: dict defocus_nm, Cs_um, A1 (nm,deg)..."""
    def v(mag, ang, n):
        return np.array([mag * np.cos(np.radians(n * ang)), mag * np.sin(np.radians(n * ang))])
    return {
        "C1": (knob.get("df", 0) + mis["df"]) * 10, "C3": (knob.get("C3", 0) + mis["C3"]) * 1e4,
        "A1": (v(*knob.get("A1", (0, 0)), 2) + np.array(mis["A1"])) * 10,
        "B2": (v(*knob.get("B2", (0, 0)), 1) + np.array(mis["B2"])) * 10,
        "A2": (v(*knob.get("A2", (0, 0)), 3) + np.array(mis["A2"])) * 10,
        "A3": (v(*knob.get("A3", (0, 0)), 4) + np.array(mis["A3"])) * 1e4,
    }
