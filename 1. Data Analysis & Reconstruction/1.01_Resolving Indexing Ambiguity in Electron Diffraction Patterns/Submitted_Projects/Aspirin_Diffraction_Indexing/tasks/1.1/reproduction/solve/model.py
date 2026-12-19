"""Build and refine an atomic model from interpreted peaks.

Elements are assigned from the chemical graph (SMILES), the two terminal atoms on
the acetyl carbon (methyl C vs carbonyl O) by bond length.  Refinement: positions,
isotropic U and overall scale against |F| with electron scattering factors,
unrestrained, numerical Gauss-Newton via scipy."""
import numpy as np
from scipy.optimize import least_squares
from cctbx import xray, crystal, miller, uctbx, adptbx
from cctbx.array_family import flex
import interpret as IT


def build(mapping, cart, cell, sg):
    elems, bonds = IT.query_graph()
    uc = uctbx.unit_cell(cell)
    idx = dict(mapping)
    # methyl C (0) vs carbonyl O (2) on atom 1: shorter bond is the C=O
    if 0 in idx and 2 in idx and 1 in idx:
        d0 = np.linalg.norm(cart[idx[0]] - cart[idx[1]]); d2 = np.linalg.norm(cart[idx[2]] - cart[idx[1]])
        if d0 < d2:
            idx[0], idx[2] = idx[2], idx[0]
    names = []; el = []; xyz = []
    count = {}
    for q in sorted(idx):
        e = elems[q]; count[e] = count.get(e, 0) + 1
        names.append(f'{e}{count[e]}'); el.append(e); xyz.append(cart[idx[q]])
    frac = np.array(uc.fractionalize(flex.vec3_double([tuple(map(float, r)) for r in xyz])))
    return names, el, frac, [(a, b) for a, b in bonds if a in idx and b in idx], sorted(idx)


def structure(names, el, frac, uiso, cell, sg):
    cs = crystal.symmetry(unit_cell=uctbx.unit_cell(cell), space_group_symbol=sg)
    sc = flex.xray_scatterer([xray.scatterer(label=n, site=tuple(map(float, x)), u=float(u), scattering_type=e)
                              for n, e, x, u in zip(names, el, frac, uiso)])
    xs = xray.structure(crystal_symmetry=cs, scatterers=sc)
    xs.scattering_type_registry(table='electron')
    return xs


def fcalc(xs, ms):
    return np.abs(ms.structure_factors_from_scatterers(xs, algorithm='direct').f_calc().data().as_numpy_array())


def r1(fo, fc):
    k = (fo * fc).sum() / (fc * fc).sum()
    return float(np.abs(fo - k * fc).sum() / fo.sum()), float(k)


# Textbook bond lengths (Allen et al., J. Chem. Soc. Perkin Trans. 2, 1987) by bond
# in the SMILES graph CC(=O)Oc1ccccc1C(=O)O.  Chemistry only; not taken from any
# crystal structure of aspirin.
IDEAL = {(0, 1): 1.49, (1, 2): 1.20, (1, 3): 1.36, (3, 4): 1.40, (4, 5): 1.39, (5, 6): 1.39, (6, 7): 1.39,
         (7, 8): 1.39, (8, 9): 1.39, (9, 4): 1.39, (9, 10): 1.48, (10, 11): 1.22, (10, 12): 1.31}


def refine(names, el, frac0, fobs_array, cell, sg, u0=0.05, cycles=2, restraints=None, sigma_d=0.03):
    """Least squares on |F| (unit weights, residuals in units of rms Fo).  With
    `restraints` = (bonds, order) the textbook bond lengths are added as
    restraints with standard deviation sigma_d (A)."""
    ms = fobs_array
    fo = ms.data().as_numpy_array()
    n = len(names)
    norm = np.sqrt((fo ** 2).mean())
    uc = uctbx.unit_cell(cell)
    O = np.array(uc.orthogonalization_matrix()).reshape(3, 3)
    pairs = []
    if restraints is not None:
        bonds, order = restraints
        pos = {q: i for i, q in enumerate(order)}
        for a, b in bonds:
            d0 = IDEAL.get((a, b), IDEAL.get((b, a)))
            if d0 is not None:
                pairs.append((pos[a], pos[b], d0))

    def unpack(p):
        return p[:3 * n].reshape(n, 3), np.clip(p[3 * n:4 * n], 0.005, 0.5)

    def res(p):
        fr, u = unpack(p)
        fc = fcalc(structure(names, el, fr, u, cell, sg), ms)
        k = (fo * fc).sum() / max((fc * fc).sum(), 1e-12)
        r = (fo - k * fc) / norm
        if pairs:
            cart = fr @ O.T
            rd = [(np.linalg.norm(cart[i] - cart[j]) - d0) / sigma_d for i, j, d0 in pairs]
            r = np.concatenate([r, rd])
        return r

    p = np.concatenate([np.asarray(frac0).ravel(), np.full(n, u0)])
    r_start = r1(fo, fcalc(structure(names, el, *unpack(p), cell, sg), ms))[0]
    out = least_squares(res, p, method='trf', x_scale=np.concatenate([np.full(3 * n, 0.01), np.full(n, 0.02)]),
                        max_nfev=40 * cycles, diff_step=1e-4)
    fr, u = unpack(out.x)
    fc = fcalc(structure(names, el, fr, u, cell, sg), ms)
    rr, k = r1(fo, fc)
    return fr, u, dict(r1_start=r_start, r1=rr, scale=k, n_refl=int(len(fo)), nfev=int(out.nfev), restrained=bool(pairs))


def geometry(frac, bonds, order, cell):
    uc = uctbx.unit_cell(cell)
    cart = np.array(uc.orthogonalize(flex.vec3_double([tuple(map(float, r)) for r in frac])))
    pos = {q: i for i, q in enumerate(order)}
    return {f'{a}-{b}': float(np.linalg.norm(cart[pos[a]] - cart[pos[b]])) for a, b in bonds}


def write_cif(path, names, el, frac, u, cell, sg, info):
    xs = structure(names, el, frac, u, cell, sg)
    import iotbx.cif
    block = xs.as_cif_block()
    cif = iotbx.cif.model.cif(); cif['aspirin_recovered'] = block
    with open(path, 'w') as f:
        print('# blind solution from experimental serial ED table; no reference used', file=f)
        for k_, v in info.items():
            print(f'# {k_}: {v}', file=f)
        print(cif, file=f)
