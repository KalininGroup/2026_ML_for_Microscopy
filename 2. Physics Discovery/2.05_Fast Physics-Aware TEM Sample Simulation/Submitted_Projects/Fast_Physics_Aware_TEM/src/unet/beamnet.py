"""BeamNet: the diffracted-beam amplitudes of a zone-axis crystal as a small network of (thickness, beam tilt x, beam tilt y).

    python beamnet.py train OUT MINUTES      tables of the reference's zone-axis multislice (offline) -> one network per crystal
The generator synthesises the exit wave from these amplitudes and the lattice geometry; see nncrystal.py."""
import math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

CRYSTALS = [("SrTiO3", (0, 0, 1)), ("Si", (1, 1, 0)), ("Si", (0, 0, 1))]
NTILT = 24000
TMAX, THMAX = 165.0, 18.0                                                   # nm, mrad


class BeamNet(nn.Module):
    """Amplitudes as a sum of damped waves in thickness: a network of the tilt gives the wave numbers, decay rates and
    weights of M 'Bloch waves'; the amplitudes follow at any thickness. Output: W (points, beams), total kept intensity."""

    def __init__(self, nbeams, M=48, width=512, depth=5, freqs=24):
        super().__init__()
        self.M, self.nb = M, nbeams
        g = torch.Generator().manual_seed(1)
        self.register_buffer("B", torch.randn(2, freqs, generator=g) * 2.5)
        layers, c = [], 2 + 2 * freqs
        for _ in range(depth):
            layers += [nn.Linear(c, width), nn.SiLU()]
            c = width
        self.f = nn.Sequential(*layers)
        self.k = nn.Linear(width, M)
        self.d = nn.Linear(width, M)
        self.c = nn.Linear(width, 2 * M * nbeams)
        self.k0 = nn.Parameter(torch.linspace(-0.6, 0.9, M))                # rad / nm
        self.d0 = nn.Parameter(torch.full((M,), -4.5))
        nn.init.normal_(self.k.weight, std=1e-3); nn.init.normal_(self.d.weight, std=1e-3); nn.init.normal_(self.c.weight, std=1e-3)

    def modes(self, th):
        x = th / THMAX
        p = 2 * math.pi * (x @ self.B)
        h = self.f(torch.cat([x, torch.sin(p), torch.cos(p)], 1))
        c = self.c(h).view(len(th), self.M, self.nb, 2)
        return self.k0 + 0.3 * self.k(h), torch.exp((self.d0 + self.d(h)).clamp(-9, 1)), c

    def forward(self, t, th):
        """t (P, T) thicknesses for each of P tilts th (P, 2) -> W (P, T, beams) complex."""
        k, d, c = self.modes(th)
        e = torch.exp(torch.complex(-d[:, None] * t[..., None], k[:, None] * t[..., None]))
        return torch.einsum("ptm,pmb->ptb", e, torch.view_as_complex(c.contiguous()))


def tables(mat, zone, step=1.0, kv=300):
    """Reference amplitudes on a grid of tilts: (tilts (P, 2) mrad, thicknesses (T,), W (P, T, beams), S (P, T), g)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mlm3 import hrtem_desc  # noqa: F401
    from tem_twin3 import multiscale as ms
    from tem_twin3.multiscale.beams import ZoneLUT
    lut = ZoneLUT(ms.material(mat), zone, kv=kv, t_max_nm=TMAX)
    g = lut.Gc @ np.array([lut.e1, lut.e2]).T
    kb = np.hypot(g[:, 0], g[:, 1]) < 5.75
    rng = np.random.default_rng(0)                                          # random tilts in a disc, not only the 0.5 mrad grid
    r, a = THMAX * np.sqrt(rng.random(NTILT)), 2 * math.pi * rng.random(NTILT)
    ij = [(float(u), float(v)) for u, v in zip(r * np.cos(a) / lut.step, r * np.sin(a) / lut.step)]
    return lut, kb, ij, g[kb]


def train(out, minutes):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); dev = "cuda"
    import multiprocessing as mp
    pick = [CRYSTALS[int(sys.argv[4])]] if len(sys.argv) > 4 else CRYSTALS
    for mat, zone in pick:
        key = "%s_%s" % (mat, "".join(map(str, zone))); t0 = time.time()
        with mp.get_context("spawn").Pool(14, initializer=_init, initargs=(mat, zone)) as pool:
            lut, kb, ij, g = tables(mat, zone)
            R = pool.map(_node, ij, chunksize=16)
        W = torch.tensor(np.stack([r[0] for r in R])); S = torch.tensor(np.stack([r[1] for r in R])); TH = torch.tensor(np.array(ij) * lut.step, dtype=torch.float32)
        T = torch.tensor((np.arange(W.shape[1]) + 1) * lut.L_nm, dtype=torch.float32); nv = 400
        print("%s: %d tilts x %d thicknesses x %d beams in %.0f s" % (key, *W.shape, time.time() - t0), flush=True)
        W, S, TH, T = W.to(dev), S.to(dev), TH.to(dev), T.to(dev); size = dict(M=64, width=768, depth=5, freqs=32); net = BeamNet(W.shape[2], **size).to(dev); tot = nn.Sequential(nn.Linear(3, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1)).to(dev)
        ps = list(net.parameters()) + list(tot.parameters()); opt = torch.optim.AdamW(ps, lr=1e-3, weight_decay=1e-6); t1 = time.time(); step = 0; sc = W.abs().pow(2).mean((0, 1)).sqrt() + 2e-3
        mods = nn.ModuleList([net, tot]); good = {k: v.detach().clone() for k, v in mods.state_dict().items()}; avg, scale = None, 1.0
        def stot(t, th): return tot(torch.stack([t / 80 - 1, (th[:, :1] / THMAX).expand_as(t), (th[:, 1:] / THMAX).expand_as(t)], -1))[..., 0]
        while True:
            el = (time.time() - t1) / (minutes * 60)
            if el >= 1: break
            for q in opt.param_groups: q["lr"] = 5e-4 * scale * min(1, step / 2000) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * el)))
            i = torch.randint(nv, len(W), (512,), device=dev); j = torch.randint(0, len(T), (512, 48), device=dev); t = T[j]
            z = net(t, TH[i]) - W[i[:, None], j]; e2 = z.real ** 2 + z.imag ** 2; l = (torch.sqrt(e2 + 1e-10) / sc.sqrt()).mean() + 4 * torch.sqrt(e2.sum(-1) + 1e-10).mean() + 2 * (stot(t, TH[i]) - S[i[:, None], j]).abs().mean()
            opt.zero_grad(set_to_none=True); l.backward(); gn = torch.nn.utils.clip_grad_norm_(ps, 1.0); step += 1
            if step % 20 == 0:
                lv = float(l.detach()); avg = lv if avg is None else avg
                if not math.isfinite(lv) or lv > 3 * avg + 0.05:            # blown up: back to the averaged weights, smaller steps
                    mods.load_state_dict(good); scale *= 0.7; opt = torch.optim.AdamW(ps, lr=1e-4, weight_decay=1e-6); avg = None
                    print("  restored at step %d, step size x %.2f" % (step, scale), flush=True); continue
                avg = 0.98 * avg + 0.02 * lv
                with torch.no_grad():
                    for k, v in mods.state_dict().items(): good[k].lerp_(v, 0.02 if step > 4000 else 0.3)
            if torch.isfinite(gn): opt.step()
            if step % 10000 == 0 or step == 500 or el > 0.999:
                with torch.no_grad():
                    f = net(T[None].expand(nv, -1), TH[:nv]); e = (f - W[:nv]).abs().pow(2).sum(-1).sqrt(); es = (stot(T[None].expand(nv, -1), TH[:nv]) - S[:nv]).abs()
                print("  step %6d  %.1f min  loss %.4f  held-out tilts |dW| mean %.4f max %.3f at 20/50/100 nm %s  total %.4f" % (step, (time.time() - t1) / 60, float(l), float(e.mean()), float(e.max()), [round(float(e[:, int(v / lut.L_nm)].mean()), 4) for v in (20, 50, 100)], float(es.mean())), flush=True)
        mods.load_state_dict(good)                                          # averaged weights
        with torch.no_grad():
            f = net(T[None].expand(nv, -1), TH[:nv]); e = (f - W[:nv]).abs().pow(2).sum(-1).sqrt(); print("  averaged weights: held-out |dW| mean %.4f max %.3f" % (float(e.mean()), float(e.max())), flush=True)
        torch.save(dict(net=net.state_dict(), tot=tot.state_dict(), g=g, nbeams=W.shape[2], L=lut.L_nm, size=size), out / (key + ".pt"))


_L = {}
def _init(mat, zone): _L["v"] = tables(mat, zone)
def _node(ij):
    lut, kb, _, _ = _L["v"]; N = lut._run(*ij)
    return N[:, kb].astype(np.complex64), np.sum(np.abs(N) ** 2, 1).astype(np.float32)


if __name__ == "__main__" and sys.argv[1] == "train":
    train(sys.argv[2], float(sys.argv[3]))
if __name__ == "__main__" and sys.argv[1] == "check":                       # error on the tilts that the training never saw
    torch.set_num_threads(4)
    for mat, zone in CRYSTALS:
        key = "%s_%s" % (mat, "".join(map(str, zone)))
        c = torch.load(Path(sys.argv[2]) / (key + ".pt"), map_location="cpu", weights_only=False)
        net = BeamNet(c["nbeams"], **c.get("size", {})); net.load_state_dict(c["net"])
        lut, kb, ij, g = tables(mat, zone)
        n = 60
        R = np.stack([lut._run(*q)[:, kb] for q in ij[:n]])
        T = torch.tensor((np.arange(R.shape[1]) + 1) * lut.L_nm, dtype=torch.float32)
        with torch.no_grad():
            W = net(T[None].expand(n, -1), torch.tensor(np.array(ij[:n]) * lut.step, dtype=torch.float32)).numpy()
        e = np.sqrt((np.abs(W - R) ** 2).sum(-1))
        print(key, "held-out tilts: |dW| mean %.4f max %.4f at 20/50/100 nm %s (|W| %s)" % (e.mean(), e.max(), [round(float(e[:, int(v / lut.L_nm)].mean()), 4) for v in (20, 50, 100)],
              [round(float(np.sqrt((np.abs(R) ** 2).sum(-1))[:, int(v / lut.L_nm)].mean()), 3) for v in (20, 50, 100)]), "parameters %.2f M" % (sum(p.numel() for p in net.parameters()) / 1e6), flush=True)
