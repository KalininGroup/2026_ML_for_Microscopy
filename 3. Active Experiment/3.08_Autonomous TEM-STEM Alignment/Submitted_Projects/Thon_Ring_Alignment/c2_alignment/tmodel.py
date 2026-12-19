"""Differentiable (torch, float64) Ronchigram model, batched and cropped. x = [C1(nm), C3(um), A1x, A1y, A2x, A2y, B2x, B2y, A3x, A3y]
(nm, A3 in um; cartesian components at n*phi for the n-fold terms: A1 2, A2 3, B2 1, A3 4).
CropModel(Nc, th_out): evaluates only the k-window of Nc x Nc pixels (same k spacing), output pixels inside th_out (mrad)."""
import numpy as np
import torch
import ronch_model as R

torch.set_num_threads(8)
LAM = R.wavelength_A(200.0)
DX = LAM / (2 * R.THMAX)
T = lambda a: torch.tensor(a, dtype=torch.float64)
SCALE = torch.tensor([10, 1e4, 10, 10, 10, 10, 10, 10, 1e4, 1e4], dtype=torch.float64)  # nm/um -> Angstrom
_t = ((np.arange(R.W) + 0.5) / R.W * 2 - 1) * R.AP * 1.08
_tx, _ty = np.meshgrid(_t, _t)
RAD = np.hypot(_tx, _ty)
_FILM_E = np.exp(1j * R.film(LAM))
_FILM_K = np.fft.fft2(_FILM_E)


class CropModel:
    def __init__(self, Nc=512, th_out=None):
        N = R.N
        self.Nc = Nc
        dxc = N * DX / Nc
        f = np.fft.fftfreq(Nc, d=dxc)
        kx, ky = np.meshgrid(f, f)
        k = np.hypot(kx, ky)
        ap = np.clip((R.AP / LAM - k) * N * DX + 0.5, 0, 1)  # aperture edge width in units of dk pixels, as in the simulator
        self.sel = torch.tensor(ap > 0).reshape(-1)
        self.apv = T(ap[ap > 0])
        kxs, kys = kx[ap > 0], ky[ap > 0]
        self.th = T(LAM * np.hypot(kxs, kys))
        self.ph = T(np.arctan2(kys, kxs))
        # band-limited film field on the crop grid
        if Nc == N:
            E = _FILM_E
        else:
            idx = np.fft.fftfreq(Nc, d=1.0 / Nc).astype(int) % N  # integer frequency indices (negative wrap)
            Fk = _FILM_K[np.ix_(idx, idx)]
            E = np.fft.ifft2(Fk) * (Nc * Nc) / (N * N)
        self.film = torch.tensor(E, dtype=torch.complex128)
        # output sampling
        th_out = th_out if th_out is not None else R.AP * 1e3
        self.out = RAD <= min(th_out * 1e-3, R.AP)
        fx, fy = _tx / LAM * N * DX, _ty / LAM * N * DX
        x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ys, xs = np.nonzero(self.out)
        self.ys, self.xs = ys, xs
        self.ax, self.ay = T((fx - x0)[ys, xs]), T((fy - y0)[ys, xs])
        self.idx = [torch.tensor(((y0[ys, xs] + dy) % Nc) * Nc + ((x0[ys, xs] + dx) % Nc)) for dy in (0, 1) for dx in (0, 1)]

    def chi(self, x):
        v = x * SCALE
        C1, C3 = v[:, 0:1], v[:, 1:2]
        A1x, A1y, A2x, A2y, Bx, By, A3x, A3y = [v[:, i:i + 1] for i in range(2, 10)]
        t2, p = self.th ** 2, self.ph[None]
        a1 = A1x * torch.cos(2 * p) + A1y * torch.sin(2 * p)
        a2 = A2x * torch.cos(3 * p) + A2y * torch.sin(3 * p)
        b2 = Bx * torch.cos(p) + By * torch.sin(p)
        a3 = A3x * torch.cos(4 * p) + A3y * torch.sin(4 * p)
        val = 0.5 * t2 * (C1 + a1) + (self.th * t2 / 3) * (a2 + 3 * b2) + 0.25 * t2 * t2 * (C3 + a3)
        return (2 * np.pi / LAM) * val

    def forward_pts(self, x):
        """intensity at the output pixels (B, P)"""
        x = x if x.dim() == 2 else x[None]
        B, Nc = x.shape[0], self.Nc
        psik = torch.zeros(B, Nc * Nc, dtype=torch.complex128)
        psik[:, self.sel] = self.apv * torch.exp(-1j * self.chi(x))
        psir = torch.fft.ifft2(psik.reshape(B, Nc, Nc)) * self.film
        I = (torch.fft.fft2(psir).abs() ** 2).reshape(B, -1)
        g = [I[:, i] for i in self.idx]
        return (g[0] * (1 - self.ax) + g[1] * self.ax) * (1 - self.ay) + (g[2] * (1 - self.ax) + g[3] * self.ax) * self.ay

    def forward(self, x):
        p = self.forward_pts(x)
        out = torch.zeros(p.shape[0], R.W, R.W, dtype=torch.float64)
        out[:, self.ys, self.xs] = p
        return out


_FULL = None


def forward(x):
    global _FULL
    if _FULL is None:
        _FULL = CropModel(512, None)
    return _FULL.forward(x)
