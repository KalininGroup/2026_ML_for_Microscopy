"""Interpret a peak list: search for the aspirin heavy-atom connectivity (from the
SMILES CC(=O)Oc1ccccc1C(=O)O, chemistry only) among map peaks."""
import numpy as np, itertools, json, sys
from cctbx import crystal, uctbx, sgtbx
from rdkit import Chem

SMILES = 'CC(=O)Oc1ccccc1C(=O)O'


def query_graph():
    m = Chem.MolFromSmiles(SMILES)
    elems = [a.GetSymbol() for a in m.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    return elems, bonds


def expand(sites, cell, sg, shell=1):
    """All symmetry copies of the peaks in cells -shell..shell. Returns cart coords,
    parent index, and the fractional coordinates."""
    uc = uctbx.unit_cell(cell); g = sgtbx.space_group_info(sg).group()
    out = []; par = []
    for i, x in enumerate(sites):
        seen = []
        for op in g:
            y = np.array(op * tuple(x)) % 1.0
            if any(np.allclose((y - z + 0.5) % 1 - 0.5, 0, atol=1e-3) for z in seen):
                continue
            seen.append(y)
            for t in itertools.product(range(-shell, shell + 1), repeat=3):
                out.append(y + np.array(t)); par.append(i)
    fr = np.array(out); par = np.array(par)
    cart = np.array(uc.orthogonalize(flex_vec(fr)))
    return cart, par, fr


def flex_vec(a):
    from cctbx.array_family import flex
    return flex.vec3_double([tuple(map(float, r)) for r in a])


def find_molecule(sites, cell, sg, dmin=1.1, dmax=1.8, nmax=None):
    """Largest sub-structure of the aspirin graph realised by bonded peaks.
    Returns (n_matched, mapping query atom -> expanded peak index, cart, parent)."""
    from scipy.spatial import cKDTree
    cart, par, fr = expand(sites[:nmax] if nmax else sites, cell, sg)
    tree = cKDTree(cart)
    pairs = tree.query_pairs(dmax, output_type='ndarray')
    d = np.linalg.norm(cart[pairs[:, 0]] - cart[pairs[:, 1]], axis=1)
    pairs = pairs[d >= dmin]
    mol = Chem.RWMol()
    for _ in range(len(cart)):
        mol.AddAtom(Chem.Atom(6))
    for i, j in pairs:
        mol.AddBond(int(i), int(j), Chem.BondType.SINGLE)
    target = mol.GetMol()
    elems, bonds = query_graph()
    # progressively smaller queries: remove terminal atoms in order of chemical 'softness'
    removal = [[], [0], [0, 2], [0, 2, 11], [0, 2, 11, 12], [0, 1, 2, 11, 12], [0, 1, 2, 3, 11, 12]]
    base = Chem.MolFromSmiles(SMILES)
    Chem.Kekulize(base, clearAromaticFlags=True)
    prm = Chem.AdjustQueryParameters.NoAdjustments()
    prm.makeAtomsGeneric = True; prm.makeBondsGeneric = True
    for rem in removal:
        keep = [i for i in range(len(elems)) if i not in rem]
        rw = Chem.RWMol(base)
        for i in sorted(rem, reverse=True):
            rw.RemoveAtom(i)
        idx = {orig: n for n, orig in enumerate(keep)}
        qm = Chem.AdjustQueryProperties(rw.GetMol(), prm)
        matches = target.GetSubstructMatches(qm, uniquify=True, maxMatches=5000)
        # require distinct parents (no atom used twice via symmetry) and planarity of the ring
        best = None
        for mt in matches:
            if len(set(par[list(mt)])) != len(mt):
                continue
            ring = [mt[list(idx.keys()).index(i)] for i in (4, 5, 6, 7, 8, 9)]
            P = cart[ring]; c = P - P.mean(0)
            sv = np.linalg.svd(c, compute_uv=False)
            planar = sv[2] / np.sqrt(len(ring))
            if planar > 0.25:
                continue
            score = planar
            if best is None or score < best[0]:
                best = (score, mt)
        if best is not None:
            mapping = {q_i: int(best[1][n]) for n, q_i in enumerate(idx.keys())}
            return len(keep), mapping, cart, par, fr
    return 0, {}, cart, par, fr


if __name__ == '__main__':
    r = json.load(open(sys.argv[1]))
    nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    for res in r['results']:
        n, mapping, cart, par, fr = find_molecule(np.array(res['sites']), r['cell'], r['sg'], nmax=nmax)
        print('attempt', res['attempt'], 'solution', res['solution'], 'cc', round(res['cc'], 3), '-> aspirin graph atoms matched:', n, 'of 13',
              '| peak ranks used:', sorted(int(par[v]) for v in mapping.values()))
