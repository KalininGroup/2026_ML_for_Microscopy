"""Keating-type valence force field for (Si-doped) graphene, in torch (autograd forces).
E = sum_bonds U_t(r) + sum_angles 1/2 k_th,c (cos th - cos th0,c)^2 + sum_C(CN3) 1/2 k_oop h^2
U_t(r) = D_t (1 - exp(-a_t (r - r0_t)))^2  (Morse; near r0 harmonic with k = 2 D a^2)
h = signed distance of a 3-coordinated C from the plane of its 3 neighbours (pi-bond flatness).
Topology (bonds) is fixed from the starting structure.
Optional smooth Si term (params ksm_2..4, wsm_2..4; si_smooth fit in coord_study.py):
E_Si = 1/2 k(N) h^2 / (1 + h^2 / w(N)^2), N = sum_j fc(r_ij; 2.1, 2.4 Å) smooth coordination, h = distance of the Si
from the local sheet plane (weighted centroid + smallest-variance axis of the atoms within fc(r; 3.3, 3.7 Å)),
k(N), w(N) = Gaussian-weighted blend of the values at N = 2, 3, 4 (width 0.25). Rotation-invariant; replaces koop_Si4/2."""
import numpy as np, torch
from ase.neighborlist import neighbor_list
from scipy.optimize import minimize
torch.set_default_dtype(torch.float64)

DEFAULT = dict(  # C-C overwritten by fit_cc, Si by fit_si
    r0_CC=1.4265, D_CC=6.0, a_CC=2.0, kth_C=6.0, cos0_C=-0.5, koop_C=5.0,
    r0_SiC=1.80, D_SiC=4.5, a_SiC=1.6, kth_Si=3.0, cos0_Si=-1/3, koop_Si=0.0)


class Topology:
    def __init__(self, atoms, rc=2.2):
        i, j, S = neighbor_list("ijS", atoms, rc)
        sym = np.array(atoms.get_chemical_symbols()); self.isSi = sym == "Si"
        self.cell = torch.tensor(np.array(atoms.cell))
        keep = i < j
        self.bi, self.bj = torch.tensor(i[keep]), torch.tensor(j[keep]); self.bS = torch.tensor(S[keep], dtype=torch.float64)
        self.btype = torch.tensor((self.isSi[i[keep]] | self.isSi[j[keep]]).astype(int))  # 0 CC, 1 SiC
        nb = [[] for _ in atoms]
        for a, b, s in zip(i, j, S): nb[a].append((b, s))
        A = []; O = []; trans = []; cell = np.array(atoms.cell); X = atoms.positions
        self.cn = np.array([len(l) for l in nb])
        for c, lst in enumerate(nb):
            for p in range(len(lst)):
                for q in range(p + 1, len(lst)):
                    A.append((c, lst[p][0], lst[q][0], *lst[p][1], *lst[q][1]))
                    v1 = X[lst[p][0]] + lst[p][1] @ cell - X[c]; v2 = X[lst[q][0]] + lst[q][1] @ cell - X[c]
                    trans.append(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2) < np.cos(np.radians(135)))
            if len(lst) == 3: O.append((c, *[x[0] for x in lst], *np.ravel([x[1] for x in lst])))
        A = np.array(A); O = np.array(O).reshape(-1, 13)
        self.ac, self.a1, self.a2 = (torch.tensor(A[:, k]) for k in range(3))
        self.aS1, self.aS2 = torch.tensor(A[:, 3:6], dtype=torch.float64), torch.tensor(A[:, 6:9], dtype=torch.float64)
        self.atype = torch.tensor(self.isSi[A[:, 0]].astype(int))
        # coordination class of the angle's centre: 0 C, 1 Si CN3, 2 Si CN4, 3 Si CN2 (other CN -> 1)
        cnc = self.cn[A[:, 0]]; cls = np.where(self.isSi[A[:, 0]], np.select([cnc == 4, cnc == 2], [2, 3], 1), 0)
        # planarity of 2- and 4-fold Si: reference = first shell (CN4) or first + second shell (CN2); z-based (sheet in xy)
        SO = []
        for c in np.where(self.isSi & np.isin(self.cn, [2, 4]))[0]:
            ref = [b for b, _ in nb[c]]
            if self.cn[c] == 2: ref += [b2 for b, _ in nb[c] for b2, _ in nb[b] if b2 != c]
            SO.append((c, 4 if self.cn[c] == 4 else 2, sorted(set(ref))))
        self.so = [(int(c), k, torch.tensor(r)) for c, k, r in SO]
        self.acls = torch.tensor(cls); self.atrans = torch.tensor(np.array(trans) & (cls == 2))  # trans pairs of 4-fold Si
        self.oc = torch.tensor(O[:, 0]); self.on = torch.tensor(O[:, 1:4]); self.oS = torch.tensor(O[:, 4:].reshape(-1, 3, 3), dtype=torch.float64)
        self.otype = torch.tensor(self.isSi[O[:, 0]].astype(int))
        i2, j2, S2 = neighbor_list("ijS", atoms, 3.8)  # candidates for the smooth Si term (coordination + local sheet)
        self.sm = [(int(c), torch.tensor(j2[i2 == c]), torch.tensor(S2[i2 == c], dtype=torch.float64)) for c in np.where(self.isSi)[0]]


def energy(x, T, p):
    g = lambda k: torch.as_tensor(p[k]) if not torch.is_tensor(p[k]) else p[k]
    st = lambda a, b: torch.stack([g(a), g(b)])
    d = x[T.bj] + T.bS @ T.cell - x[T.bi]; r = d.norm(dim=1)
    D, a, r0 = st("D_CC", "D_SiC")[T.btype], st("a_CC", "a_SiC")[T.btype], st("r0_CC", "r0_SiC")[T.btype]
    E = (D * (1 - torch.exp(-a * (r - r0))) ** 2).sum()
    v1 = x[T.a1] + T.aS1 @ T.cell - x[T.ac]; v2 = x[T.a2] + T.aS2 @ T.cell - x[T.ac]
    cos = (v1 * v2).sum(1) / (v1.norm(dim=1) * v2.norm(dim=1))
    if "kth_Si4" in p:  # coordination-dependent Si angle term (coord_study.py); 4-fold: cis pairs only
        kt = torch.stack([g("kth_C"), g("kth_Si"), g("kth_Si4"), g("kth_Si2")])[T.acls]
        c0 = torch.stack([g("cos0_C"), g("cos0_Si"), g("cos0_Si4"), g("cos0_Si2")])[T.acls]
        E = E + (0.5 * kt * (cos - c0) ** 2 * (~T.atrans)).sum()
        if "ksm_3" in p:
            E = E + si_smooth(x, T, p)
        for c, k, ref in T.so:  # Si planarity, only when koop_Si4 / koop_Si2 are given
            kk = p.get(f"koop_Si{k}", 0.0)
            if (torch.is_tensor(kk) and kk.requires_grad) or kk: E = E + 0.5 * g(f"koop_Si{k}") * (x[c, 2] - x[ref, 2].mean()) ** 2
    else:  # original single Si term (all results before coord_study.py)
        E = E + (0.5 * st("kth_C", "kth_Si")[T.atype] * (cos - st("cos0_C", "cos0_Si")[T.atype]) ** 2).sum()
    if len(T.oc):
        v = x[T.on] + torch.einsum("nki,ij->nkj", T.oS, T.cell) - x[T.oc][:, None, :]
        n = torch.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], dim=1); h = (v[:, 0] * n).sum(1) / n.norm(dim=1)
        E = E + (0.5 * st("koop_C", "koop_Si")[T.otype] * h ** 2).sum()
    return E


def fc(r, r1, r2):
    """Smooth cutoff: 1 below r1, 0 above r2, cosine in between."""
    t = ((r - r1) / (r2 - r1)).clamp(0, 1); return 0.5 * (1 + torch.cos(np.pi * t))


def si_smooth(x, T, p, parts=False):
    """Smooth, rotation-invariant Si out-of-plane term (see module docstring). parts=True returns [(N, h, E)] per Si."""
    g = lambda k: torch.as_tensor(p[k]) if not torch.is_tensor(p[k]) else p[k]
    kk = torch.stack([g("ksm_2"), g("ksm_3"), g("ksm_4")]); ww = torch.stack([g("wsm_2"), g("wsm_3"), g("wsm_4")])
    E = torch.zeros(()); out = []
    for c, j, S in T.sm:
        v = x[j] + S @ T.cell - x[c]; r = v.norm(dim=1)
        N = fc(r, 2.1, 2.4).sum(); ws = fc(r, 3.3, 3.7)
        cen = (ws[:, None] * v).sum(0) / ws.sum(); d = v - cen
        C = (ws[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0) / ws.sum()
        n = torch.linalg.eigh(C)[1][:, 0]  # smallest-variance axis = local sheet normal
        h = -(cen * n).sum()  # Si position (origin) relative to the local centroid, along the normal
        b = torch.exp(-0.5 * ((N - torch.tensor([2.0, 3.0, 4.0])) / 0.25) ** 2); b = b / b.sum()
        k, w = (b * kk).sum(), (b * ww).sum()
        e = 0.5 * k * h ** 2 / (1 + h ** 2 / w ** 2); E = E + e; out.append((float(N), float(h), float(e)))
    return out if parts else E


def forces(atoms, T, p):
    x = torch.tensor(atoms.positions, requires_grad=True); E = energy(x, T, p)
    (gr,) = torch.autograd.grad(E, x); return E.item(), -gr.numpy()


def relax(atoms, p, T=None, gtol=1e-6, fixz=()):
    T = T or Topology(atoms); a = atoms.copy(); x0 = a.positions.ravel().copy()
    bounds = [(None, None)] * len(x0)
    for i in fixz: bounds[3 * i + 2] = (x0[3 * i + 2], x0[3 * i + 2])
    def fg(xf):
        x = torch.tensor(xf.reshape(-1, 3), requires_grad=True); E = energy(x, T, p)
        (gr,) = torch.autograd.grad(E, x); return E.item(), gr.numpy().ravel()
    r = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bounds if len(fixz) else None, options=dict(maxiter=20000, gtol=gtol))
    a.positions = r.x.reshape(-1, 3); a.info["E_vff"] = r.fun; return a
