"""Synthetic image pairs with exactly known deformation.

Convention (Lagrangian): a material point at reference position X moves to x = X + u(X).
The deformed image satisfies I_def(X + u(X)) = I_ref(X).  To render I_def on its pixel grid we
invert the map with a fixed-point iteration X <- y - u(X).  Pixels y that have no pre-image
(the opening of a crack) are filled with a dark "crack" grey value and flagged.

Textures are high-resolution rasters (factor f >= 1.5 relative to the output grid) sampled with
bicubic interpolation and 2x2 supersampling (pixel integration), so the rendered images are
close to band-limited and interpolation bias in the *ground truth* is negligible compared with
the 0.01 px level we try to measure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .interp import prefilter, sample as bsample

# --------------------------------------------------------------------------------------------
# Textures
# --------------------------------------------------------------------------------------------


def _gauss_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of a (B,1,H,W) tensor."""
    if sigma <= 0:
        return img
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    img = F.conv2d(F.pad(img, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    img = F.conv2d(F.pad(img, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return img


def _lowfreq(h, w, scale, g, device):
    """Smooth Gaussian random field with correlation length ~scale (pixels)."""
    ds = max(1.0, scale / 2.0)
    hh, ww = max(4, int(math.ceil(h / ds)) + 4), max(4, int(math.ceil(w / ds)) + 4)
    n = torch.randn(1, 1, hh, ww, generator=g, device=device)
    n = _gauss_blur(n, min(scale / ds, (min(hh, ww) - 1) / 3.01))
    n = F.interpolate(n, size=(h, w), mode="bicubic", align_corners=False)
    return (n - n.mean()) / (n.std() + 1e-8)


def _jittered_boundaries(length, period, jitter, g, device):
    """Random 1-D cell boundaries covering [-length, length]."""
    n = int(2 * length / (period * (1 - jitter))) + 4
    steps = period * (1 + jitter * (2 * torch.rand(n, generator=g, device=device) - 1))
    b = torch.cumsum(steps, 0)
    return b - b[n // 2] - period * torch.rand(1, generator=g, device=device)


def gamma_prime_texture(h: int, w: int, period: float, g: torch.Generator, device="cuda") -> torch.Tensor:
    """Procedural imitation of a Ni-superalloy gamma/gamma' microstructure (SEM, BSE contrast).

    Dark cuboids (gamma') separated by bright channels (gamma), arranged on a jittered,
    rotated grid, with a few 'grains/dendrites' of different orientation and a low-frequency
    brightness modulation.  Returns (1,1,h,w) in [0,1].
    """
    yy, xx = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    out = torch.zeros(h, w, device=device)
    # partition into regions (Voronoi on a few seeds) with different orientations
    nreg = int(torch.randint(1, 4, (1,), generator=g, device=device).item())
    seeds = torch.rand(nreg, 2, generator=g, device=device) * torch.tensor([w, h], device=device)
    d = torch.stack([(xx - s[0]) ** 2 + (yy - s[1]) ** 2 for s in seeds])
    region = d.argmin(0)
    base_theta = float(torch.rand(1, generator=g, device=device).item()) * math.pi / 2
    L = math.hypot(h, w)
    for r in range(nreg):
        th = base_theta + float(0.25 * torch.randn(1, generator=g, device=device).item()) * (r > 0)
        p = period * float(1 + 0.25 * (torch.rand(1, generator=g, device=device).item() - 0.5))
        a = xx * math.cos(th) + yy * math.sin(th)
        b = -xx * math.sin(th) + yy * math.cos(th)
        ba = _jittered_boundaries(L, p, 0.35, g, device)
        bb = _jittered_boundaries(L, p, 0.35, g, device)
        ia = torch.searchsorted(ba, a.flatten().contiguous()).view(h, w).clamp(1, len(ba) - 1)
        ib = torch.searchsorted(bb, b.flatten().contiguous()).view(h, w).clamp(1, len(bb) - 1)
        da = torch.minimum(a - ba[ia - 1], ba[ia] - a)
        db = torch.minimum(b - bb[ib - 1], bb[ib] - b)
        # channel width varies per cell
        cw = p * (0.07 + 0.07 * torch.rand(len(ba) + 1, generator=g, device=device))
        wch = cw[ia]
        dist = torch.minimum(da, db)
        channel = torch.exp(-(dist / wch) ** 2)
        # merged cuboids: randomly remove some boundaries
        cell_hash = (ia * 7919 + ib * 104729) % 997
        keep = (torch.rand(997, generator=g, device=device) > 0.15)[cell_hash]
        channel = torch.where(keep | (da < db), channel, torch.exp(-(da / wch) ** 2))
        cube_val = 0.25 + 0.2 * torch.rand(997, generator=g, device=device)[(cell_hash * 31) % 997]
        tex = cube_val * (1 - channel) + (0.75 + 0.15 * torch.rand(1, generator=g, device=device)) * channel
        out = torch.where(region == r, tex, out)
    out = out.view(1, 1, h, w)
    out = _gauss_blur(out, 0.04 * period + 0.6)
    lf = _lowfreq(h, w, 6 * period, g, device)
    out = out + 0.06 * lf + 0.02 * torch.randn(1, 1, h, w, generator=g, device=device)
    out = _gauss_blur(out, 0.7)
    return out.clamp(0, 1)


def speckle_texture(h: int, w: int, period: float, g: torch.Generator, device="cuda") -> torch.Tensor:
    """Classic random speckle: thresholded Gaussian random field (blob size ~ period/2)."""
    n = _lowfreq(h, w, period / 4, g, device)
    t = torch.sigmoid(3.0 * n)
    t = _gauss_blur(t, 0.6)
    return (0.1 + 0.8 * t).clamp(0, 1)


class RealTextureBank:
    """Random crops from real reference images, usable as high-res texture sources."""

    def __init__(self, images: list[np.ndarray], masks: list[np.ndarray] | None = None, device="cuda"):
        self.imgs = [torch.from_numpy(im.astype(np.float32) / 255.0).to(device)[None, None] for im in images]
        self.imgs = [_gauss_blur(im, 0.5) for im in self.imgs]  # mild pre-filter -> closer to band-limited
        self.masks = masks
        self.device = device

    def sample(self, h: int, w: int, g: torch.Generator) -> torch.Tensor:
        for _ in range(100):
            k = int(torch.randint(len(self.imgs), (1,), generator=g, device=self.device).item())
            im = self.imgs[k]
            H, W = im.shape[-2:]
            if H < h or W < w:
                continue
            y0 = int(torch.randint(0, H - h + 1, (1,), generator=g, device=self.device).item())
            x0 = int(torch.randint(0, W - w + 1, (1,), generator=g, device=self.device).item())
            if self.masks is not None and self.masks[k] is not None:
                if self.masks[k][y0:y0 + h, x0:x0 + w].mean() < 0.999:
                    continue
            crop = im[..., y0:y0 + h, x0:x0 + w]
            # random flips / 90deg rotation for diversity
            if torch.rand(1, generator=g, device=self.device).item() < 0.5:
                crop = crop.flip(-1)
            if torch.rand(1, generator=g, device=self.device).item() < 0.5:
                crop = crop.flip(-2)
            return crop.contiguous()
        raise RuntimeError("could not sample a valid crop")


# --------------------------------------------------------------------------------------------
# Displacement fields (analytic, evaluated at arbitrary reference coordinates, in pixels)
# --------------------------------------------------------------------------------------------


@dataclass
class Field:
    """Sum of analytic components.  __call__(X, Y) -> (u, v), all tensors in output pixels."""

    kind: str
    comps: list = field(default_factory=list)
    crack: dict | None = None

    def __call__(self, X, Y):
        u = torch.zeros_like(X)
        v = torch.zeros_like(X)
        for c in self.comps:
            du, dv = c(X, Y)
            u = u + du
            v = v + dv
        if self.crack is not None:
            du, dv = _crack_disp(X, Y, **self.crack)
            u = u + du
            v = v + dv
        return u, v


def _affine(t, A, c):
    def f(X, Y):
        x, y = X - c[0], Y - c[1]
        return t[0] + A[0][0] * x + A[0][1] * y, t[1] + A[1][0] * x + A[1][1] * y
    return f


def _gauss_bumps(centers, sigmas, amps):
    def f(X, Y):
        u = torch.zeros_like(X)
        v = torch.zeros_like(X)
        for (cx, cy), s, (au, av) in zip(centers, sigmas, amps):
            g = torch.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * s * s))
            u = u + au * g
            v = v + av * g
        return u, v
    return f


def _sinus(amp, period, angle, phase, comp_angle):
    k = 2 * math.pi / period
    def f(X, Y):
        s = amp * torch.sin(k * (X * math.cos(angle) + Y * math.sin(angle)) + phase)
        return s * math.cos(comp_angle), s * math.sin(comp_angle)
    return f


def _shear_band(c, normal_angle, width, jump, slip_angle):
    n = (math.cos(normal_angle), math.sin(normal_angle))
    def f(X, Y):
        d = (X - c[0]) * n[0] + (Y - c[1]) * n[1]
        s = 0.5 * jump * (1 + torch.tanh(d / width))
        return s * math.cos(slip_angle), s * math.sin(slip_angle)
    return f


def _crack_disp(X, Y, tip, angle, opening, length, sliding=0.0, nu=0.3):
    """Williams / LEFM near-tip displacement field (modes I + II, plane stress) of a crack that
    runs from the image edge to `tip`; `angle` is the propagation direction (mouth -> tip).
    Continuous everywhere except across the crack faces (theta = +-pi).  Scaled such that the
    crack opening (mode I jump) at a distance `length` behind the tip equals `opening` px and
    the mode II jump equals `sliding` px."""
    t = (math.cos(angle), math.sin(angle))
    nrm = (-t[1], t[0])
    dx, dy = X - tip[0], Y - tip[1]
    s = dx * t[0] + dy * t[1]          # along the propagation direction (ahead of tip > 0)
    d = dx * nrm[0] + dy * nrm[1]
    r = torch.sqrt(s * s + d * d + 1e-12)
    th = torch.atan2(d, s)              # crack faces at +-pi
    kap = (3 - nu) / (1 + nu)
    sq = torch.sqrt(r)
    c2, s2 = torch.cos(th / 2), torch.sin(th / 2)
    A1 = opening / (2 * (kap + 1) * math.sqrt(length))
    A2 = sliding / (2 * (kap + 1) * math.sqrt(length))
    ux = A1 * sq * c2 * (kap - 1 + 2 * s2 ** 2) + A2 * sq * s2 * (kap + 1 + 2 * c2 ** 2)
    uy = A1 * sq * s2 * (kap + 1 - 2 * c2 ** 2) - A2 * sq * c2 * (kap - 1 - 2 * s2 ** 2)
    return ux * t[0] + uy * nrm[0], ux * t[1] + uy * nrm[1]


def crack_mask(X, Y, tip, angle, **_):
    """True on points lying on the crack line behind the tip (within 0.5 px)."""
    t = (math.cos(angle), math.sin(angle))
    nrm = (-t[1], t[0])
    dx, dy = X - tip[0], Y - tip[1]
    s = dx * t[0] + dy * t[1]
    d = dx * nrm[0] + dy * nrm[1]
    return (s < 0) & (d.abs() < 0.5)


FIELD_KINDS = ["translation", "rotation", "tension", "shear", "affine", "gauss", "sinus", "band", "crack"]


def random_field(kind: str, h: int, w: int, rng: np.random.Generator, scale: float = 1.0) -> Field:
    """Random displacement field of a given kind.  `scale` multiplies strain/disp magnitudes."""
    c = (w / 2, h / 2)
    t = rng.uniform(-3, 3, 2) * scale
    if rng.random() < 0.3:
        t = rng.uniform(-0.6, 0.6, 2) * scale  # many purely sub-pixel cases
    t = [float(x) for x in t]
    A0 = [[0.0, 0.0], [0.0, 0.0]]
    comps = []
    crack = None
    L = min(h, w)
    if kind == "translation":
        comps.append(_affine(t, A0, c))
    elif kind == "rotation":
        th = math.radians(rng.uniform(-1.0, 1.0)) * scale
        comps.append(_affine(t, [[math.cos(th) - 1, -math.sin(th)], [math.sin(th), math.cos(th) - 1]], c))
    elif kind == "tension":
        e = rng.uniform(-0.03, 0.03) * scale
        nu = rng.uniform(0.25, 0.5)
        phi = rng.uniform(0, math.pi)
        R = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
        A = R @ np.diag([e, -nu * e]) @ R.T
        comps.append(_affine(t, A.tolist(), c))
    elif kind == "shear":
        gm = rng.uniform(-0.03, 0.03) * scale
        A = [[0, gm], [0, 0]] if rng.random() < 0.5 else [[0, 0], [gm, 0]]
        comps.append(_affine(t, A, c))
    elif kind == "affine":
        A = (rng.uniform(-0.02, 0.02, (2, 2)) * scale).tolist()
        comps.append(_affine(t, A, c))
    elif kind == "gauss":
        n = int(rng.integers(1, 5))
        centers = [(rng.uniform(0, w), rng.uniform(0, h)) for _ in range(n)]
        sig = [rng.uniform(0.06, 0.3) * L for _ in range(n)]
        amps = [tuple(float(a) for a in rng.uniform(-2.0, 2.0, 2) * scale) for _ in range(n)]
        comps += [_affine(t, A0, c), _gauss_bumps(centers, sig, amps)]
    elif kind == "sinus":
        comps.append(_affine(t, (rng.uniform(-0.01, 0.01, (2, 2)) * scale).tolist(), c))
        comps.append(_sinus(rng.uniform(0.1, 1.0) * scale, rng.uniform(0.15, 1.0) * L,
                            rng.uniform(0, math.pi), rng.uniform(0, 2 * math.pi), rng.uniform(0, math.pi)))
    elif kind == "band":
        comps.append(_affine(t, A0, c))
        comps.append(_shear_band((rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h), rng.uniform(0, math.pi),
                                 rng.uniform(2, 25), rng.uniform(0.5, 3.0) * scale, rng.uniform(0, 2 * math.pi)))
    elif kind == "crack":
        e = rng.uniform(0.0, 0.01) * scale
        comps.append(_affine(t, [[0, 0], [0, e]], c))
        ang = rng.uniform(-0.3, 0.3) + (math.pi if rng.random() < 0.5 else 0.0)
        tip = (w / 2 + rng.uniform(-0.2, 0.2) * w, h / 2 + rng.uniform(-0.2, 0.2) * h)
        crack = dict(tip=tip, angle=ang, opening=float(rng.uniform(0.5, 6.0) * scale), length=0.5 * w,
                     sliding=float(rng.uniform(-0.5, 0.5)))
    else:
        raise ValueError(kind)
    return Field(kind, comps, crack)


# --------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------

_SUB = [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)]


def _sample(coef: torch.Tensor, X: torch.Tensor, Y: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Sample a texture (B-spline coefficients `coef` (Hs,Ws)) covering the output grid (h,w)
    at output-pixel coordinates (X,Y).  Output pixel x maps to source (x + 0.5) * f - 0.5."""
    Hs, Ws = coef.shape
    return bsample(coef, (X + 0.5) * (Ws / w) - 0.5, (Y + 0.5) * (Hs / h) - 0.5)


def invert_field(fld: Field, Yx: torch.Tensor, Yy: torch.Tensor, iters: int = 40):
    """Solve X + u(X) = y by fixed-point iteration.  Returns X, Y, residual."""
    X, Y = Yx.clone(), Yy.clone()
    for it in range(iters):
        u, v = fld(X, Y)
        Xn, Yn = Yx - u, Yy - v
        if it % 6 == 5:
            ch = torch.maximum((Xn - X).abs().max(), (Yn - Y).abs().max())
            X, Y = Xn, Yn
            if fld.crack is None and float(ch) < 1e-5:
                break
        else:
            X, Y = Xn, Yn
    u, v = fld(X, Y)
    res = torch.hypot(X + u - Yx, Y + v - Yy)
    return X, Y, res


@dataclass
class Pair:
    ref: torch.Tensor   # (h,w) float [0,1]
    deff: torch.Tensor  # (h,w)
    flow: torch.Tensor  # (2,h,w) true displacement u,v at reference pixels
    valid: torch.Tensor  # (h,w) bool: reference pixel has a well-defined, visible match
    disc: torch.Tensor  # (h,w) bool: within 3 px of a displacement discontinuity (crack)
    kind: str


def render_pair(src: torch.Tensor, fld: Field, h: int, w: int, degr: dict | None = None,
                g: torch.Generator | None = None) -> Pair:
    dev = src.device
    src = prefilter(src[0, 0] if src.dim() == 4 else src)
    yy, xx = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32),
                            torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
    ox = torch.tensor([o[0] for o in _SUB], device=dev).view(4, 1, 1)
    oy = torch.tensor([o[1] for o in _SUB], device=dev).view(4, 1, 1)
    sx, sy = xx[None] + ox, yy[None] + oy               # 2x2 supersampling, batched
    ref = _sample(src, sx, sy, h, w).mean(0)
    X, Y, res = invert_field(fld, sx, sy)
    val = _sample(src, X, Y, h, w)
    bad = res > 0.05
    gap = bad.float().mean(0)
    crack_grey = 0.03
    deff = torch.where(bad, torch.full_like(val, crack_grey), val).mean(0)
    u, v = fld(xx, yy)
    flow = torch.stack([u, v])
    valid = torch.ones(h, w, dtype=torch.bool, device=dev)
    disc = torch.zeros(h, w, dtype=torch.bool, device=dev)
    if fld.crack is not None:
        # discontinuity zone: true displacement differs strongly from a 3 px neighbourhood
        uu = F.max_pool2d(flow[None], 7, 1, 3)[0] + F.max_pool2d(-flow[None], 7, 1, 3)[0]
        disc = uu.amax(0) > 0.5 * max(0.2, fld.crack["opening"] * 0.2)
        # pixels whose deformed position falls into the crack gap of the deformed image
        xd = (xx + u).clamp(0, w - 1).round().long()
        yd = (yy + v).clamp(0, h - 1).round().long()
        valid = gap[yd, xd] < 0.5
    if fld.kind.startswith("fem_"):
        uu = F.max_pool2d(flow[None], 7, 1, 3)[0] + F.max_pool2d(-flow[None], 7, 1, 3)[0]
        disc = uu.amax(0) > 1.0   # > ~15 % local strain: crack-like slit / extreme localisation
    # outside the image after deformation -> invalid
    valid &= (xx + flow[0] >= 0) & (xx + flow[0] <= w - 1) & (yy + flow[1] >= 0) & (yy + flow[1] <= h - 1)
    if degr:
        ref, deff = degrade(ref, deff, degr, g)
    return Pair(ref, deff, flow, valid, disc, fld.kind)


def degrade(ref, deff, d: dict, g=None):
    """Imaging nuisances: noise (independent in both images), brightness/contrast/gamma on the
    deformed image, blur, 8-bit quantisation."""
    dev = ref.device
    if d.get("blur", 0) > 0:
        deff = _gauss_blur(deff[None, None], d["blur"])[0, 0]
    a, b, gam = d.get("contrast", 1.0), d.get("brightness", 0.0), d.get("gamma", 1.0)
    deff = (deff.clamp(1e-4, 1) ** gam) * a + b
    s = d.get("noise", 0.0)
    if s > 0:
        ref = ref + s * torch.randn(ref.shape, generator=g, device=dev)
        deff = deff + s * torch.randn(deff.shape, generator=g, device=dev)
    if d.get("quantize", True):
        ref = torch.round(ref.clamp(0, 1) * 255) / 255
        deff = torch.round(deff.clamp(0, 1) * 255) / 255
    return ref, deff


def random_degradation(rng: np.random.Generator, strength: float = 1.0) -> dict:
    return dict(noise=float(rng.uniform(0.003, 0.03) * strength),
                contrast=float(1 + rng.uniform(-0.15, 0.15) * strength),
                brightness=float(rng.uniform(-0.05, 0.05) * strength),
                gamma=float(1 + rng.uniform(-0.1, 0.1) * strength),
                blur=float(rng.uniform(0, 0.8) * strength) if rng.random() < 0.3 else 0.0,
                quantize=True)


def make_source(kind: str, h: int, w: int, f: float, period_out: float, g, bank: RealTextureBank | None, device="cuda"):
    """High-res texture source covering an (h,w) output grid at oversampling factor f."""
    Hs, Ws = int(round(h * f)), int(round(w * f))
    if kind == "gamma":
        return gamma_prime_texture(Hs, Ws, period_out * f, g, device)
    if kind == "speckle":
        return speckle_texture(Hs, Ws, period_out * f, g, device)
    if kind == "real":
        assert bank is not None
        return bank.sample(Hs, Ws, g)
    raise ValueError(kind)


def sample_pair(rng: np.random.Generator, g: torch.Generator, h: int, w: int, bank=None,
                tex_probs=(0.45, 0.15, 0.40), kinds=None, scale=1.0, degr_strength=1.0, device="cuda") -> Pair:
    tex = rng.choice(["gamma", "speckle", "real"], p=np.array(tex_probs) / np.sum(tex_probs))
    if tex == "real" and bank is None:
        tex = "gamma"
    f = float(rng.uniform(1.5, 3.0))
    period = float(rng.uniform(6, 22))
    src = make_source(tex, h, w, f, period, g, bank, device)
    kind = rng.choice(kinds or FIELD_KINDS)
    fld = random_field(kind, h, w, rng, scale)
    return render_pair(src, fld, h, w, random_degradation(rng, degr_strength), g)
