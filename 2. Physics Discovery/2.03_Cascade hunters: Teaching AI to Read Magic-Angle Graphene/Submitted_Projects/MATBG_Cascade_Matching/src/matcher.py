"""Calibration-profiled template matcher. For each of the 86 theory maps: search the axis calibration (7 nonlinear numbers),
solve per-column gain, tip background and c-weight in closed form, score with a per-column robust likelihood.
The set of gate columns present in a file is NOT used as information (it would leak the hidden calibration)."""
import numpy as np, torch
from cascade_hunters.io import theory_index, load_theory
IDX = theory_index(); C = len(IDX)
TH, EP, WW = (np.array([r[k] for r in IDX]) for k in ("theta", "eps", "w0w1"))
VF = np.arange(-85, 85.01, 0.25); NUF = np.round(np.arange(-4, 4.001, 0.02), 3)
SIG = np.array([0.1, .5, 1., 1.5, 2., 2.5, 3., 3.6]); SN = np.array([0., .02, .04, .06])
#            V_cnp  dV_rel  c_nl  dE0  gamma  sig_E  sig_nu
LO = np.array([-1.6, -.09, -.15, -1.6, -1.5, 0.1, 0.]); HI = np.array([1.6, .09, .15, 1.6, 1.5, 3.6, .065])

def build(dev):
    xs, ws = np.polynomial.hermite_e.hermegauss(7); ws = ws/ws.sum()
    lib = torch.empty((C, len(SN), len(SIG), len(NUF), len(VF), 2), dtype=torch.float16, device=dev)
    for c, r in enumerate(IDX):
        t = load_theory(r["name"]); w = torch.tensor(t.w, device=dev, dtype=torch.float32)
        A = torch.tensor(np.stack([t.Af, t.Ac]), device=dev, dtype=torch.float32)
        i0 = int(round((VF[0]-t.w[0])/.25)); A = A/A[0][:, i0:i0+len(VF)].mean()
        F = torch.fft.rfft(A, dim=-1); k = torch.fft.rfftfreq(len(t.w), .25, device=dev)
        B = torch.stack([torch.fft.irfft(F*torch.exp(-2*(np.pi*k*s)**2), n=len(t.w), dim=-1)[..., i0:i0+len(VF)] for s in SIG])  # s,2,nu,V
        for a, sn in enumerate(SN):
            W = np.zeros((len(NUF), len(t.nu)))
            for x, q in zip(xs, ws):
                j = np.abs(t.nu[None]-np.clip(NUF+sn*x, -4, 4)[:, None]).argmin(1); W[np.arange(len(NUF)), j] += q
            lib[c, a] = torch.einsum("nm,scmv->snvc", torch.tensor(W, device=dev, dtype=torch.float32), B).half()
    return lib

class Matcher:
    def __init__(s, dev="cuda:0", seed=0):
        s.dev = dev; s.lib = build(dev); s.flat = s.lib.view(-1, 2); s.nv = len(VF); s.seed = seed
        s.lo, s.hi = (torch.tensor(x, device=dev, dtype=torch.float32) for x in (LO, HI)); s.sig = torch.tensor(SIG, device=dev, dtype=torch.float32)
    def load(s, didv, gate, bias, stride):
        from scipy.ndimage import gaussian_filter1d
        sm = np.abs(gaussian_filter1d(didv, 2., axis=0)); sg = np.hypot(.05*sm, .015*np.median(didv)) / np.sqrt(1)
        f = lambda x: torch.tensor(np.asarray(x), device=s.dev, dtype=torch.float32)
        s.V = f(bias[::stride]); s.d = f(didv[::stride].T); s.iw = 1/f(sg[::stride].T)**2; s.g = f(gate)
    def loss(s, c, p):
        """c (B,), p (B,7) -> (B,) minus log-likelihood per effective sample, lower is better."""
        B = len(c); dV = 9.5*(1+p[:, 1:2]); y = s.g[None]-p[:, :1]; n0 = y/dV; nu = n0
        for _ in range(3): nu = (y-p[:, 2:3]*nu*nu)/dV
        ni = ((nu.clamp(-4, 4)+4)/.02).round().long()
        sn = (p[:, 6]/.02).round().long().clamp(0, len(SN)-1)
        si = (torch.searchsorted(s.sig, p[:, 5].contiguous())-1).clamp(0, len(SIG)-2); fs = (p[:, 5]**2-s.sig[si]**2)/(s.sig[si+1]**2-s.sig[si]**2)
        E = (s.V[None, None]-p[:, 3, None, None]-p[:, 4, None, None]*nu[..., None]+85)/.25
        e0 = E.floor().clamp(0, s.nv-2).long(); fe = (E-e0)[..., None]; M = 0.
        for k, wk in ((0, 1-fs), (1, fs)):
            row = ((c*len(SN)+sn)*len(SIG)+si+k)[:, None]*len(NUF)+ni
            b = row[..., None]*s.nv+e0
            M = M + wk[:, None, None, None]*(s.flat[b].float()*(1-fe)+s.flat[b+1].float()*fe)
        mf, mc = M[..., 0], M[..., 1]; v = (s.V/75)[None, None]; r = torch.zeros(B, 1, 1, device=s.dev); h = torch.zeros(B, 2, device=s.dev)
        for it in range(3):
            tau = 1+h[:, 0, None, None]*v+h[:, 1, None, None]*v*v; m = (mf+r*mc)*tau
            g = (s.iw*s.d*m).sum(-1)/(s.iw*m*m).sum(-1); gm = g[..., None]*m; res = s.d-gm
            q = (s.iw*res*res).mean(-1)
            if it == 2: break
            cw = (1/(q+.03))[..., None]*s.iw
            X = torch.stack([gm*v, gm*v*v, g[..., None]*mc*tau], -1)
            X = X - (s.iw[..., None]*X*m[..., None]).sum(2, keepdim=True)/(s.iw*m*m).sum(-1)[..., None, None]*m[..., None]
            H = torch.einsum("bjvx,bjv,bjvy->bxy", X, cw.expand(B, -1, -1), X); R = torch.einsum("bjvx,bjv->bx", X, cw*res)
            H = H + torch.diag_embed(1e-3*torch.diagonal(H, dim1=1, dim2=2)+1e-6); z = torch.linalg.solve(H, R)
            h = (h+z[:, :2]).clamp(-.8, .8); r = (r+z[:, 2, None, None]).clamp(0, .35)
        return .5*torch.log(q+.03).mean(-1)
    def batched(s, c, p, bs):
        return torch.cat([s.loss(c[i:i+bs], p[i:i+bs]) for i in range(0, len(c), bs)])
    @torch.no_grad()
    def fit(s, didv, gate, bias, n0=384, keep=24, pop=96, gens=14, bs=2048):
        gen = torch.Generator(s.dev).manual_seed(s.seed)
        s.load(didv, gate, bias, 4)
        sob = torch.quasirandom.SobolEngine(7, scramble=True, seed=s.seed).draw(n0).to(s.dev); P0 = s.lo+sob*(s.hi-s.lo)
        c = torch.arange(C, device=s.dev).repeat_interleave(n0); L = s.batched(c, P0.repeat(C, 1), bs).view(C, n0)
        best = L.min(1).values; top = best.argsort()[:keep]
        s.load(didv, gate, bias, 2)
        el = P0[L[top].argsort(1)[:, :20]]                       # keep,20,7 : differential-evolution population
        X = torch.cat([el, P0[L[top].argsort(1)[:, 20:pop]]], 1); K = len(top); cc = top.repeat_interleave(pop)
        Lx = s.batched(cc, X.reshape(-1, 7), bs).view(K, pop)
        for t in range(gens):
            b = X.gather(1, Lx.argsort(1)[:, torch.randint(0, max(4, 16-t), (pop,), generator=gen, device=s.dev)][..., None].expand(-1, -1, 7))
            i, j = (torch.randint(0, pop, (K, pop), generator=gen, device=s.dev)[..., None].expand(-1, -1, 7) for _ in range(2))
            Y = X + .7*(b-X) + .6*(X.gather(1, i)-X.gather(1, j))
            Y = torch.where(torch.rand(K, pop, 7, generator=gen, device=s.dev) < .9, Y, X); Y = torch.minimum(torch.maximum(Y, s.lo), s.hi)
            Ly = s.batched(cc, Y.reshape(-1, 7), bs).view(K, pop); ok = Ly < Lx
            X = torch.where(ok[..., None], Y, X); Lx = torch.where(ok, Ly, Lx)
        out = np.full(C, np.inf); m = Lx.min(1); tp = top.cpu().numpy(); out[tp] = m.values.cpu().numpy()
        par = np.full((C, 7), np.nan); par[tp] = X[torch.arange(K, device=s.dev), m.indices].cpu().numpy()
        return out, par
