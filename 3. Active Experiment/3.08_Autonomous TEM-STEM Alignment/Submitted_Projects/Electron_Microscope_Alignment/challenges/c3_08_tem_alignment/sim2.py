"""Ronchigrams of a film that does not repeat: multislice in torch on abTEM's potentials, the same steps as abTEM (checked against its stored images: python sim2.py check CASE FOLDER, with FOLDER/wide_CASE.npz from independent_test.py)."""
import math, sys, time
import numpy as np, torch
from independent_test import AP, LAM, W, KINDS, OFF, phase
L, n = KINDS["wide"]
E0 = 200e3; SIGMA = 2 * math.pi * 9.1093837e-31 * (1 + E0 / 510998.95) * 1.602176634e-19 * LAM * 1e-10 / 6.62607015e-34 ** 2 * 1e-10      # rad per (V A)


class Wide:
    def __init__(self, pot, dev):
        d = np.load(pot); self.dev = dev; self.thick = float(d["thick"]); f = torch.fft.fftfreq(n, L / n, device=dev, dtype=torch.float64); kx, ky = torch.meshgrid(f, f, indexing="ij"); k = torch.hypot(kx, ky)
        cut = n / L / 2 * 2 / 3; taper = .01 * n / L; s = (cut - k) / taper; band = torch.where(k < cut - taper, 1., torch.where(k > cut, 0., .5 - .5 * torch.cos(math.pi * s.clamp(0, 1)))).float()
        self.T = []
        for v in d["V"]:
            t = torch.polar(torch.ones(n, n, device=dev), torch.tensor(v * SIGMA, device=dev)); self.T.append(torch.fft.ifft2(torch.fft.fft2(t) * band))
        self.P = [torch.polar(band, (-math.pi * LAM * float(z) * k ** 2).float()) for z in d["dz"]]
        self.A = ((AP - k * LAM) / (LAM / L) + .5).clamp(0, 1).float(); self.on = self.A > 0; self.kx, self.ky = kx[self.on], ky[self.on]
        u = torch.tensor(((np.arange(4 * W) + .5) / (4 * W) * 2 - 1) * AP * 1.08 / LAM * L, device=dev); self.i0 = u.floor().long(); self.w = (u - self.i0).float()

    def far(self, w):
        q = w.real ** 2 + w.imag ** 2; i, j = self.i0 % n, (self.i0 + 1) % n; a = self.w
        r = q[i] * (1 - a)[:, None] + q[j] * a[:, None]; r = r[:, i] * (1 - a) + r[:, j] * a      # axis 0 = x
        return r.T.reshape(W, 4, W, 4).mean((1, 3))

    def image(self, p, sx=0., sy=0.):
        """p: the ten numbers in the beam; sx, sy: movement of the film (A)."""
        chi = phase_t(p, self.kx * LAM, self.ky * LAM) + 2 * math.pi * (self.kx * (L / 2 - sx) + self.ky * (L / 2 - sy))
        F = torch.zeros(n, n, dtype=torch.complex64, device=self.dev); F[self.on] = torch.polar(self.A[self.on], (-(chi % (2 * math.pi))).float())
        flat = self.far(F); flat = flat[flat > .9 * flat.max()].mean(); w = torch.fft.ifft2(F)
        for t, pr in zip(self.T, self.P): w = torch.fft.ifft2(torch.fft.fft2(w * t) * pr)
        return self.far(torch.fft.fft2(w)) / flat

    def series(self, p, offs, shifts=None, spread=(0.,)):
        X = []
        for i, o in enumerate(offs):
            s = (0., 0.) if shifts is None else shifts[i]; x = 0
            for d in spread: x = x + self.image(np.asarray(p) + (o + d) * np.eye(10)[0], *s) / len(spread)
            X.append(x.cpu().numpy())
        return np.stack(X).astype("f4")


def phase_t(p, tx, ty):
    r, f, k = torch.hypot(tx, ty), torch.atan2(ty, tx), 2 * math.pi / LAM; c, s = torch.cos, torch.sin
    return k * (.5 * r ** 2 * 10 * (p[0] + p[2] * c(2 * f) + p[3] * s(2 * f)) + r ** 3 * 10 * (p[4] * c(f) + p[5] * s(f)) + r ** 3 / 3 * 10 * (p[6] * c(3 * f) + p[7] * s(3 * f)) + .25 * r ** 4 * 1e4 * (p[1] + p[8] * c(4 * f) + p[9] * s(4 * f)))


if __name__ == "__main__":
    c = int(sys.argv[2]); t = time.time(); M = Wide(f"pot/pot_{c}.npz", "cpu"); d = np.load(f"{sys.argv[3]}/wide_{c}.npz"); print("load", time.time() - t); t = time.time()
    for j in (0, 11, 13):
        x = M.image(d["p"] + OFF[j] * np.eye(10)[0]).numpy(); y = d["x"][j]; u = np.hypot(*np.meshgrid(*[np.linspace(-1.08, 1.08, W)] * 2)) < .97; print(f"CHECK|{c}|offset {OFF[j]}|rms difference / contrast {(x - y)[u].std() / y[u].std():.4f}|mean {x[u].mean():.5f} {y[u].mean():.5f}|{time.time() - t:.0f} s", flush=True)
