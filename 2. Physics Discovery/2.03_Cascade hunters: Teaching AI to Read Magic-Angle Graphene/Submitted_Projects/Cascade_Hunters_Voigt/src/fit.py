"""Physics template fit: for every grid cascade, optimise the measurement nuisance parameters
(gate calibration V_cnp, lever arm, non-linearity, bias offset, tip gating, broadening, c weight) by
random search + 2 rounds of local refinement on the GPU, maximising the Pearson correlation between
the prepared data map and the rendered theory map (same preparation as the organiser baseline:
clip >= 0, per-column unit mean, 1.5 meV Gaussian smoothing along bias)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__)))=="_checks" else os.path.dirname(os.path.abspath(__file__)))
import common, numpy as np, torch
from scipy.ndimage import gaussian_filter1d
import cascade_hunters as ch
from cascade_hunters._pseudoexp import broaden
torch.set_num_threads(4)
DV = 9.5
DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.14)

def prep(M, bias, emax, smooth=1.5):
    sel = np.abs(bias) <= emax
    M = np.clip(np.asarray(M, float)[sel], 0, None)
    M = M / (M.mean(0, keepdims=True) + 1e-12)
    return gaussian_filter1d(M, smooth / abs(bias[1] - bias[0]), axis=0), bias[sel]

class Library:
    """Theory maps on a regular nu grid (0.1, nearest converged point) and a fine w grid, for several
    (broadening sigma_E, r_cf) variants. tensor L: (n_cand, n_var, n_nu, n_w)."""
    def __init__(self, wmax=95.0, variants=((0.0, 0.0), (1.5, 0.0), (3.0, 0.0), (0.0, 0.25), (1.5, 0.25))):
        self.index = ch.theory_index(); self.names = [r["name"] for r in self.index]
        self.nu = np.round(np.arange(-4, 4.0001, 0.1), 2); self.variants = variants
        Ls = []
        for nm in self.names:
            c = ch.load_theory(nm); sel = np.abs(c.w) <= wmax; self.w = c.w[sel]
            ii = np.array([np.argmin(np.abs(c.nu - n)) for n in self.nu])
            V = []
            for sig, r in variants:
                L = (c.Af + r * c.Ac)[ii]
                if sig > 0:
                    L = broaden(L, c.w, 0.0, 0.0, sig)
                V.append(L[:, sel])
            Ls.append(np.stack(V))
        self.L = torch.tensor(np.stack(Ls), dtype=torch.float32, device=DEV)
        self.mu = {nm: None for nm in self.names}

    def render(self, ci, vi, nu_true, bias, shift, smooth_px):
        """ci (P,), vi (P,), nu_true (P, J), shift (P, J); bias (I,) -> maps (P, I, J), prepared."""
        P, J = nu_true.shape
        k = torch.clamp(torch.round((nu_true + 4) / 0.1), 0, len(self.nu) - 1).long()           # nearest theory point
        E = bias[None, :, None] - shift[:, None, :]                                               # (P, I, J)
        x = (E - self.w[0]) / (self.w[1] - self.w[0])
        x0 = torch.clamp(torch.floor(x), 0, len(self.w) - 2); fr = torch.clamp(x - x0, 0, 1); x0 = x0.long()
        R = self.L[ci[:, None], vi[:, None], k]                                                   # (P, J, n_w)
        R = R.transpose(1, 2)                                                                     # (P, n_w, J)
        g0 = torch.gather(R, 1, x0); g1 = torch.gather(R, 1, x0 + 1)
        M = g0 * (1 - fr) + g1 * fr
        M = M.clamp(min=0); M = M / (M.mean(1, keepdim=True) + 1e-12)
        if smooth_px > 0:
            h = int(np.ceil(3 * smooth_px)); t = torch.arange(-h, h + 1, device=DEV, dtype=torch.float32)
            ker = torch.exp(-0.5 * (t / smooth_px) ** 2); ker = (ker / ker.sum())[None, None, :]
            Mt = M.transpose(1, 2).reshape(-1, 1, M.shape[1])
            Mt = torch.nn.functional.conv1d(torch.nn.functional.pad(Mt, (h, h), mode="replicate"), ker)
            M = Mt.reshape(P, J, -1).transpose(1, 2)
        return M

RANGES = dict(  # half-widths of the search box, in the pseudo-gate convention G = 9.5 * nu_nominal [V]
    pseudo=dict(V_cnp=1.4, dV=0.08, c_nl=0.14, dE0=1.4, gamma=1.4),
    real=dict(V_cnp=4.0, dV=0.15, c_nl=0.4, dE0=6.0, gamma=3.0))

def nu_from_gate(G, V_cnp, dVrel, c_nl):
    dv = DV * (1 + dVrel)
    a, b, c = c_nl, dv, V_cnp - G
    lin = (G - V_cnp) / dv
    disc = torch.clamp(b * b - 4 * a * c, min=1e-9)
    quad = (-b + torch.sqrt(disc)) / (2 * torch.where(torch.abs(a) < 1e-9, torch.full_like(a, 1e-9), a))
    return torch.where(torch.abs(a) < 1e-6, lin, quad)

def fit_map(lib, didv, bias, nu_nom, emax=60.0, mode="pseudo", n_rand=384, n_ref=2, seed=0, cands=None):
    """Returns per-candidate best correlation and nuisance parameters (dict of arrays)."""
    rng = np.random.default_rng(seed)
    Y, b = prep(didv, bias, emax)
    ok = np.isfinite(Y).all(0)
    Y, nu_nom = Y[:, ok], np.asarray(nu_nom)[ok]
    Yt = torch.tensor(Y, dtype=torch.float32, device=DEV); Yc = Yt - Yt.mean(); Yn = Yc / Yc.norm()
    bt = torch.tensor(b, dtype=torch.float32, device=DEV)
    G = torch.tensor(DV * nu_nom, dtype=torch.float32, device=DEV)
    smooth_px = 1.5 / abs(bias[1] - bias[0])
    R = RANGES[mode]; keys = list(R)
    cands = np.arange(len(lib.names)) if cands is None else np.asarray(cands)
    nv = len(lib.variants)
    best = dict(corr=np.full(len(cands), -np.inf), var=np.zeros(len(cands), int), **{k: np.zeros(len(cands)) for k in keys})

    def evaluate(ci, vi, th):
        out = []
        for s in range(0, len(ci), 768 * 101 // max(len(nu_nom), 1)):
            sl = slice(s, s + 768 * 101 // max(len(nu_nom), 1))
            T = {k: torch.tensor(th[k][sl], dtype=torch.float32, device=DEV)[:, None] for k in keys}
            nu = nu_from_gate(G[None, :], T["V_cnp"], T["dV"], T["c_nl"])
            sh = T["dE0"] + T["gamma"] * nu
            M = lib.render(torch.tensor(ci[sl], device=DEV), torch.tensor(vi[sl], device=DEV), nu, bt, sh, smooth_px)
            Mc = M - M.mean((1, 2), keepdim=True)
            out.append(((Mc * Yn).sum((1, 2)) / (Mc.flatten(1).norm(dim=1) + 1e-12)).cpu().numpy())
        return np.concatenate(out)

    # round 0: random box search (always includes the nominal calibration), all variants
    th = {k: rng.uniform(-R[k], R[k], n_rand) for k in keys}
    for k in keys:
        th[k][0] = 0.0
    for pos, c in enumerate(cands):
        for v in range(nv):
            sc = evaluate(np.full(n_rand, c), np.full(n_rand, v), th)
            i = int(np.argmax(sc))
            if sc[i] > best["corr"][pos]:
                best["corr"][pos] = sc[i]; best["var"][pos] = v
                for k in keys:
                    best[k][pos] = th[k][i]
    # local refinement around the best point of every candidate
    for r in range(n_ref):
        scale = 0.35 / (r + 1); n = 128
        ci = np.repeat(cands, n); vi = np.repeat(best["var"], n)
        th = {k: np.clip(np.repeat(best[k], n) + rng.normal(0, scale * R[k], len(ci)), -R[k], R[k]) for k in keys}
        sc = evaluate(ci, vi, th).reshape(len(cands), n)
        for pos in range(len(cands)):
            i = int(np.argmax(sc[pos]))
            if sc[pos, i] > best["corr"][pos]:
                best["corr"][pos] = sc[pos, i]
                for k in keys:
                    best[k][pos] = th[k][pos * n + i]
    best["names"] = [lib.names[c] for c in cands]
    return best

def render_best(lib, best, pos, bias, nu_nom, emax=60.0):
    """Rendered prepared theory map for candidate position pos (numpy (I, J)) on the data grid."""
    b = bias[np.abs(bias) <= emax]
    G = torch.tensor(DV * np.asarray(nu_nom), dtype=torch.float32, device=DEV)[None]
    T = {k: torch.tensor([best[k][pos]], dtype=torch.float32, device=DEV)[:, None] for k in ("V_cnp", "dV", "c_nl", "dE0", "gamma")}
    nu = nu_from_gate(G, T["V_cnp"], T["dV"], T["c_nl"]); sh = T["dE0"] + T["gamma"] * nu
    ci = torch.tensor([lib.names.index(best["names"][pos])], device=DEV)
    M = lib.render(ci, torch.tensor([best["var"][pos]], device=DEV), nu, torch.tensor(b, dtype=torch.float32, device=DEV), sh,
                   1.5 / abs(bias[1] - bias[0]))
    return M[0].cpu().numpy(), nu[0].cpu().numpy()
