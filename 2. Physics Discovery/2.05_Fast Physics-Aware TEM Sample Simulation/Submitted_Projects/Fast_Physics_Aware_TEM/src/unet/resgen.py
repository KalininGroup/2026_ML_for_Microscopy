"""Physics first, network second: the U-Net corrects the physics exit wave of particles and films (film texture from the
mesoscale wave, no seed). Crystals and grains: physics alone. A zero correction gives exactly the physics image."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlm3 import hrtem_desc as hd  # noqa: E402
import hkgen as G  # noqa: E402
import nnfeat as N  # noqa: E402
import resbase  # noqa: E402
from model import ResLens, Surrogate  # noqa: E402

CKPT = os.environ.get("HK_RES", str(Path(__file__).resolve().parent / "unet_res.pt"))
PAD = 16                                                                    # overlap over which the corrections are blended
PHYSICS = ("Si_wedge_dislocations", "SrTiO3_ion_milled", "Si_bicrystal_glued", "HEA_film", "Si3N4_ceramic_IGF", "steel_P_segregation")
_M = {}


def network(dev=None):
    if not _M:
        dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        c = torch.load(CKPT, map_location=dev)
        net = Surrogate(fast=c.get("fast", False), cin=c["cin"], ch=tuple(c["ch"])).to(dev).eval()
        net.load_state_dict(c["ema"])
        _M.update(net=net.to(memory_format=torch.channels_last), lens=ResLens(pad=PAD).to(dev), dev=dev, use=c.get("use"), film=c.get("film", "old"))
    return _M["net"], _M["lens"], _M["dev"]


class Ready:
    """Mesoscale wave of a patch computed beforehand, in the form that nnfeat.features takes."""

    def __init__(self, w):
        self.w = w

    def at(self, c):
        return self.w


def channels(q, desc, i0, j0, w):
    """The inputs of the network besides the physics wave: all of them (w: mesoscale wave of the patch), or only the film
    thickness (channel 9), which is cheap."""
    if _M["use"] != [9]:
        x = N.features(desc, i0, j0, Ready(w))[0]
        return x if _M["use"] is None else x[_M["use"]]
    from tem_twin3.multiscale.context import RenderContext
    from tem_twin3.multiscale.wave import Window
    f, kv = q.film, float(desc["optics"]["kv"])
    ctx = RenderContext(q.optics, hd.patch_centre(desc, i0, j0, N.PATCH), Window(0.0, 0.0, N.NW, N.D0), hd.PX_NM, "meso", (0.0, 0.0), seed=q.sp.seed)
    if f.geom is not None:
        t = f.geom.combine(*ctx.field(f.geom.parts, f.geom.edge_scale(), key="film"), N.D0)
    else:
        t = ctx.field(lambda X, Y: f.thickness_fn(X, Y, N.D0), f.scale, key="film")
    dmu = f.mat.mu_per_nm(kv, min(120.0, q.optics["lam_nm"] * 0.5 / N.D * 1e3)) - f.mat.mu_per_nm(kv, 120.0)
    return (5 * dmu * np.clip(t, 0, None)).astype(np.float32)[None]


def beam_sum(b, gb, sel, k0, f, ze, t, h, zt, lam, tau, x, y, ii, jj):
    """Sum over the beams of a particle for all its pixels (ParticleWaves.pass_through), on the GPU."""
    T = lambda v, ty: torch.from_numpy(np.ascontiguousarray(v)).to("cuda", ty)
    g = gb[sel, :2] + h
    g2 = (g * g).sum(1)
    c1 = 2 * np.pi * gb[sel, 2] + np.pi * lam * g2 - 2 * np.pi * (g @ np.asarray(tau))
    c0 = -np.pi * lam * g2 * zt + 2 * np.pi * (g @ np.asarray(tau)) * zt
    X, Y = (T(np.exp(2j * np.pi * np.outer(g[:, k], v)), torch.complex64) for k, v in ((0, x), (1, y)))
    A, c0, c1 = T(b[:, sel].T, torch.complex64), T(c0, torch.float64), T(c1, torch.float64)
    k0, f, ze, ii, jj = T(k0, torch.int64), T(f, torch.float32), T(ze, torch.float64), T(ii, torch.int64), T(jj, torch.int64)
    t2 = T(-np.pi * lam * (h @ h) * t, torch.float64)
    out = torch.zeros(len(k0), dtype=torch.complex64, device="cuda")
    step = max(1, int(1.5e7 // max(1, len(k0))))                            # beams at a time
    for s in range(0, len(sel), step):
        e = slice(s, s + step)
        ph = torch.remainder(c0[e, None] + c1[e, None] * ze[None] + t2[None], 2 * np.pi).float()
        out += ((A[e][:, k0] * (1 - f) + A[e][:, k0 + 1] * f) * torch.polar(torch.ones_like(ph), ph) * X[e][:, jj] * Y[e][:, ii]).sum(0)
    return out.cpu().numpy()


def generate(desc):
    G.TEXTURE, G.TILE = "meso", 64.0
    if desc["sample"] in PHYSICS:
        return G.generate(desc)
    try:
        return corrected(desc)
    except RuntimeError as e:                                               # about 3 GB are needed on the GPU; from now on without it
        if _M.get("dev") == "cpu" or not torch.cuda.is_available():
            raise
        print("resgen: the GPU failed (%s), going on with the CPU" % str(e).split("\n")[0][:100], file=sys.stderr, flush=True)
    _M.clear()
    try:
        torch.cuda.empty_cache()
    except RuntimeError:
        pass
    network("cpu")
    return corrected(desc)


@torch.no_grad()
def corrected(desc):
    net, lens, dev = network()
    G.FILM = _M["film"]
    q, n, p = resbase.Field(desc), desc["frame"]["n"], N.PATCH
    base, fix, wsum = np.zeros((n, n)), np.zeros((n + 2 * PAD,) * 2), np.zeros((n + 2 * PAD,) * 2)
    r = np.clip((np.arange(p + 2 * PAD) + 0.5) / (2 * PAD), 0, 1)
    w = np.minimum(r, r[::-1])
    w = w[:, None] * w[None, :]
    df = torch.full((1,), float(desc["optics"]["defocus_nm"]), device=dev)
    G.BEAM_SUM = beam_sum if dev == "cuda" else None

    def patch(i, j, meso, w):
        psi, inc = q.wave(i, j, meso)
        return np.stack([psi.real, psi.imag, inc]).astype(np.float32), channels(q, desc, i, j, w)
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:             # the twin itself is called from one thread only
        jobs = []
        for a in range(0, n, 2 * p):
            for b in range(0, n, 2 * p):
                meso = q.meso(a + p, b + p)                                 # one mesoscale window for four patches
                ij = ((a, b), (a, b + p), (a + p, b), (a + p, b + p))
                jobs.append((ij, [ex.submit(patch, i, j, meso, None if _M["use"] == [9] else N.meso_wave(desc, i, j)) for i, j in ij]))
        for ij, f in jobs:
            B, x = (torch.from_numpy(np.stack(v)).to(dev) for v in zip(*[k.result() for k in f]))
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                d = net.net(torch.cat([x, lens.down(B)], 1).contiguous(memory_format=torch.channels_last)).float()
            o = df.expand(4)
            for (i, j), I0, I1 in zip(ij, lens(torch.zeros_like(d), B, o).cpu().numpy(), lens(d, B, o).cpu().numpy()):
                base[i:i + p, j:j + p] = I0[PAD:-PAD, PAD:-PAD]
                s = (slice(i, i + p + 2 * PAD), slice(j, j + p + 2 * PAD))
                fix[s] += w * (I1 - I0)
                wsum[s] += w
    c = slice(PAD, PAD + n)
    out = base + fix[c, c] / wsum[c, c]
    return (out + G.DITHER * np.random.default_rng(0).standard_normal(out.shape)).astype(np.float32)
