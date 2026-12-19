"""GPU Ronchigram simulator (PyTorch) with the same optics as TEM-view, but with random specimens and shot noise.

TEM-view always images the same noise-free carbon film. Training on it would teach a network that one film, so
training uses a new random film for every sample; TEM-view is used only to test.

Aberration vector p (10 values): C1 [nm], C3 [um], A1 x,y [nm], B2 x,y [nm], A2 x,y [nm], A3 x,y [um], where the
n-fold terms are (mag cos(n angle), mag sin(n angle)). UNIT converts p to the phase at 30 mrad in units of pi/4, the unit
of the challenge score.
"""
import math

import torch

LAM = 12.2643 / math.sqrt(200e3 * (1 + 0.978476e-6 * 200e3))  # wavelength at 200 kV, Angstrom
AP, N, W = 0.045, 512, 256
THMAX = max(0.065, AP * 1.25)
DX = LAM / (2 * THMAX)
RANGE = torch.tensor([40, 60, 118, 118, 2520, 2520, 2520, 2520, 15, 15.0])  # largest hidden value of each term
_q = (2 * math.pi / LAM) / (math.pi / 4)
_t = 0.030
UNIT = torch.tensor([_q * .5 * _t**2 * 10, _q * .25 * _t**4 * 1e4] + [_q * .5 * _t**2 * 10] * 2
                    + [_q * _t**3 * 10] * 2 + [_q / 3 * _t**3 * 10] * 2 + [_q * .25 * _t**4 * 1e4] * 2)


def basis(tx, ty):
    """Phase (rad) per unit of each element of p at scattering angles tx, ty (rad)."""
    r2, ph = tx**2 + ty**2, torch.atan2(ty, tx)
    r = r2.sqrt()
    k = 2 * math.pi / LAM
    return torch.stack([
        k * .5 * r2 * 10, k * .25 * r2**2 * 1e4,
        k * .5 * r2 * 10 * torch.cos(2 * ph), k * .5 * r2 * 10 * torch.sin(2 * ph),
        k * r * r2 * 10 * torch.cos(ph), k * r * r2 * 10 * torch.sin(ph),
        k / 3 * r * r2 * 10 * torch.cos(3 * ph), k / 3 * r * r2 * 10 * torch.sin(3 * ph),
        k * .25 * r2**2 * 1e4 * torch.cos(4 * ph), k * .25 * r2**2 * 1e4 * torch.sin(4 * ph)])


class Ronchigram:
    def __init__(self, device="cuda"):
        self.dev = device
        f = torch.fft.fftfreq(N, d=DX, device=device)
        ky, kx = torch.meshgrid(f, f, indexing="ij")
        k = torch.hypot(kx, ky)
        self.k = k
        self.A = ((AP / LAM - k) * N * DX + .5).clamp(0, 1)
        self.B = (basis(kx * LAM, ky * LAM) * (self.A > 0)).flatten(1)      # 10 x N^2
        u = ((torch.arange(W, device=device) + .5) / W * 2 - 1) * AP * 1.08
        ty, tx = torch.meshgrid(u, u, indexing="ij")
        self.mask = torch.hypot(tx, ty) <= AP
        fx, fy = tx / LAM * N * DX, ty / LAM * N * DX
        x0, y0 = fx.floor().long(), fy.floor().long()
        self.ax, self.ay = fx - x0, fy - y0
        g = lambda a, b: ((b % N) * N + (a % N)).flatten()
        self.idx = [g(x0, y0), g(x0 + 1, y0), g(x0, y0 + 1), g(x0 + 1, y0 + 1)]

    def film(self, b, blur=None, rms=None):
        """b random weak-phase carbon films; grain size and strength vary from film to film."""
        blur = torch.empty(b, 1, 1, device=self.dev).uniform_(.5, 1.2) if blur is None else blur
        rms = torch.empty(b, 1, 1, device=self.dev).uniform_(.25, .65) if rms is None else rms
        z = torch.fft.fft2(torch.randn(b, N, N, device=self.dev)) * torch.exp(-2 * (math.pi * self.k * blur) ** 2)
        z[:, 0, 0] = 0
        f = torch.fft.ifft2(z).real
        return f / f.std(dim=(1, 2), keepdim=True) * rms

    def carbon(self, b, slices=3):
        """b films closer to real ones, b x slices x N x N, and their total thickness (A). Half have the grain of film(), half the sharper look of single atoms
        (the fall-off of an atom's potential, and few pairs of atoms closer than a bond length); weak and strong, from a flat sheet to 12 nm thick."""
        u = lambda lo, hi: torch.empty(b, 1, 1, 1, device=self.dev).uniform_(lo, hi)
        grain = torch.exp(-2 * (math.pi * self.k * u(.05, 1.2)) ** 2)
        atom = torch.exp(-2 * (math.pi * self.k * u(0., .3)) ** 2) / (1 + (2 * math.pi * self.k * u(.1, .5)) ** 2) * (1 - u(0., .9) * torch.exp(-(self.k * u(.8, 1.8)) ** 2))
        z = torch.fft.fft2(torch.randn(b, slices, N, N, device=self.dev)) * torch.where(u(0, 1) < .5, grain, atom); z[..., 0, 0] = 0
        f = torch.fft.ifft2(z).real; rms = torch.exp(u(math.log(.05), math.log(.65)))
        return f / f.sum(1, keepdim=True).std(dim=(2, 3), keepdim=True) * rms, u(0., 120.)[:, 0, 0, 0] * (u(0, 1)[:, 0, 0, 0] < .8)

    def through(self, p, film, thick):
        """As __call__ for films of several slices: the beam spreads on its way from one slice to the next. The focus is counted from the middle of the film."""
        chi = (p @ self.B).view(-1, N, N); dz = (thick / film.shape[1])[:, None, None]; q2 = math.pi * LAM * self.k ** 2
        w = torch.polar(self.A.expand_as(chi), -chi + q2 * dz * (film.shape[1] - 1) / 2)
        for j in range(film.shape[1]):
            if j: w = torch.polar(torch.ones_like(chi), -q2 * dz) * w
            w = torch.fft.fft2(torch.fft.ifft2(w) * torch.polar(torch.ones_like(film[:, j]), film[:, j]))
        return self.read(w)

    def __call__(self, p, film):
        """p: b x 10, film: b x N x N (rad) -> b x W x W intensity."""
        chi = (p @ self.B).view(-1, N, N)
        psi = torch.fft.ifft2(torch.polar(self.A.expand_as(chi), -chi))
        return self.read(torch.fft.fft2(psi * torch.polar(torch.ones_like(film), film)))

    def read(self, z):
        """Intensity of the far field on the detector."""
        q = (z.real**2 + z.imag**2).flatten(1)
        v = [q[:, i].view(-1, W, W) for i in self.idx]
        out = (v[0] * (1 - self.ax) + v[1] * self.ax) * (1 - self.ay) + (v[2] * (1 - self.ax) + v[3] * self.ax) * self.ay
        return out * self.mask


def standardise(x, mask):
    """Remove brightness and contrast inside the aperture: b x c x W x W -> same shape."""
    m = mask.to(x.dtype)
    n = m.sum()
    mu = (x * m).sum((-1, -2), keepdim=True) / n
    sd = ((((x - mu) * m) ** 2).sum((-1, -2), keepdim=True) / n).sqrt() + 1e-6
    return (x - mu) / sd * m
