"""Torch Ronchigram forward model (replica of TEM-view Ronch.compute), parameter vector in 'mis' units:
p = [C1 nm, A1x, A1y nm, B2x, B2y nm, A2x, A2y nm, C3 um, A3x, A3y um] (vectors at n*angle)."""
import numpy as np, torch
import ronch_model as rm

torch.set_default_dtype(torch.float64)
NAMES = ["C1", "A1x", "A1y", "B2x", "B2y", "A2x", "A2y", "C3", "A3x", "A3y"]
SCALE = np.array([10, 10, 10, 10, 10, 10, 10, 1e4, 1e4, 1e4])  # to Å

m = rm.APW > 0
th, ph = rm.TH[m], rm.PH[m]
t2 = th * th
BASIS = np.stack([0.5 * t2, 0.5 * t2 * np.cos(2 * ph), 0.5 * t2 * np.sin(2 * ph),
                  th * t2 * np.cos(ph), th * t2 * np.sin(ph), th * t2 / 3 * np.cos(3 * ph), th * t2 / 3 * np.sin(3 * ph),
                  0.25 * t2 * t2, 0.25 * t2 * t2 * np.cos(4 * ph), 0.25 * t2 * t2 * np.sin(4 * ph)]) * (2 * np.pi / rm.LAM)
BASIS = torch.tensor(BASIS * SCALE[:, None])
IDX = torch.tensor(np.flatnonzero(m.ravel()))
APW = torch.tensor(rm.APW[m])
# bilinear sampling as index/weight lists over the inside pixels
ins = rm.INSIDE
x0, y0 = np.floor(rm.FX[ins]).astype(int), np.floor(rm.FY[ins]).astype(int)
ax, ay = rm.FX[ins] - x0, rm.FY[ins] - y0
SIDX = torch.tensor(np.stack([(y0 % rm.N) * rm.N + x0 % rm.N, (y0 % rm.N) * rm.N + (x0 + 1) % rm.N,
                              ((y0 + 1) % rm.N) * rm.N + x0 % rm.N, ((y0 + 1) % rm.N) * rm.N + (x0 + 1) % rm.N]))
SW = torch.tensor(np.stack([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay]))
INS = torch.tensor(ins)
PHI = torch.tensor(np.exp(1j * rm.film().astype(np.float64)))


def to_vec(knob):
    """knob dict (defocus_nm, Cs_um, A1=(mag,deg) ...) -> p-vector units."""
    v = lambda mag, ang, n: [mag * np.cos(np.radians(n * ang)), mag * np.sin(np.radians(n * ang))]
    return np.array([knob.get("df", 0), *v(*knob.get("A1", (0, 0)), 2), *v(*knob.get("B2", (0, 0)), 1),
                     *v(*knob.get("A2", (0, 0)), 3), knob.get("C3", 0), *v(*knob.get("A3", (0, 0)), 4)], float)


def mis_vec(mis):
    return np.array([mis["df"], *mis["A1"], *mis["B2"], *mis["A2"], mis["C3"], *mis["A3"]], float)


def ronch(p):
    """p: (B,10) tensor of true aberrations -> (B, n_inside) sampled Ronchigram values."""
    chi = p @ BASIS
    P = torch.zeros(p.shape[0], rm.N * rm.N, dtype=torch.complex128)
    P[:, IDX] = APW * torch.exp(-1j * chi)
    psi = torch.fft.ifft2(P.view(-1, rm.N, rm.N))
    I = torch.fft.fft2(psi * PHI).abs().pow(2).view(p.shape[0], -1)
    return (I[:, SIDX] * SW).sum(1)


def to_image(v):
    out = np.zeros((rm.W, rm.W), np.float32); out[rm.INSIDE] = v; return out
