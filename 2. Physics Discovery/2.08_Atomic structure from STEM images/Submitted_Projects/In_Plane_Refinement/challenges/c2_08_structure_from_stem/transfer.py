"""Heights seen in all training crystals with the same arrangement in the plane. python transfer.py val|train|test WORKERS [TAG]
A projection shows positions in the plane (ours are right within about .005 A) but no heights. For each crystal: every reference with the same stoichiometry whose
projection matches, its sites put in the order of ours, its heights. train = leave-one-out on the references, the data on which heights.py learns.
Validation and test answers are never read here for choosing anything; for val the true heights are stored for scoring only."""
import collections, json, pickle, sys, warnings
import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure
from solve import ROOT, References, lat2, split, zr
from data import load
warnings.filterwarnings("ignore")
M = StructureMatcher(stol=.3, angle_tol=8, ltol=.25, primitive_cell=False, scale=True)
MAXREF = 60


def flat(L, el, xy, h):
    """The projection: all atoms at the same height, the real one carried along as a property."""
    n = len(el); m = np.zeros((3, 3)); m[:2, :2] = L; m[2, 2] = 40.
    return Structure(Lattice(m), list(el), np.column_stack([xy, np.full(n, .5)]), site_properties=dict(h=list(map(float, h))))


def moved(q, r):
    """Reference r on the sites of q: heights in the order of q, mean distance in the plane (A); None if the projections differ."""
    try: s = M.get_s2_like_s1(q, r)
    except Exception: return None
    if s is None or len(s) != len(q): return None
    f = s.frac_coords - q.frac_coords; f -= f.round(); u = (f @ q.lattice.matrix)[:, :2]; u -= u.mean(0)
    h = np.array(s.site_properties["h"], float); return h - h.mean(), float(np.sqrt((u ** 2).sum(1).mean()))


def centred(d): h = d["x"][:, 2] * d["abc"][2]; return h - h.mean()


def one(i):
    L, el, xy, formula, own, truth = QUERY[i]; q = flat(L, el, xy, np.zeros(len(el))); n = len(el); area = abs(np.linalg.det(L)); seen, out = {}, []
    o = [o for o in REFS.options(formula) if len(o[1]) == n and o[0]["id"] != own]; o.sort(key=lambda t: t[3])
    tried = 0
    for d, e, s, chem in o:
        if len(out) >= MAXREF or tried > 250: break
        if abs(np.log(abs(np.linalg.det(d["L"])) * s * s / area)) > .5: continue
        tried += 1; r = moved(q, flat(d["L"] * s, e, d["x"][:, :2], centred(d)))
        if r: out.append(dict(ref=d["id"], chem=chem, h=r[0], dev=r[1], scale=s, area=abs(np.linalg.det(d["L"])), el0=elements(e, d, r)))
    t = None
    if truth is not None:
        r = moved(q, flat(truth["L"], truth["el"], truth["x"][:, :2], centred(truth))) if len(truth["el"]) == n else None; t = r and r[0]
    return dict(i=i, id=own, L=L, el=list(el), xy=xy, formula=formula, refs=out, truth=t)


def elements(e, d, r):
    """Which element of the reference stands for each element of the formula."""
    return dict(zip(e, d["el"]))


if __name__ == "__main__":
    from multiprocessing import Pool
    what, w = sys.argv[1], int(sys.argv[2]); tr, va = split(); full = load("train") if what != "val" and len(sys.argv) > 3 and sys.argv[3] == "full" else tr
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    if what == "train": QUERY = [(lat2(d["abc"], d["ang"][2]), d["el"], d["x"][:, :2], d["formula"], d["id"], dict(d, L=lat2(d["abc"], d["ang"][2]))) for d in full]
    else:
        D = {d["id"]: d for d in (va if what == "val" else load("test"))}; R = json.load(open(ROOT / f"outputs/2.08/chosen_{what}.json")); QUERY = []
        for i, p, *_ in R:
            if p: d = D[i]; QUERY.append((np.array(p["L"]), p["el"], np.array(p["x"])[:, :2], d["formula"], i, dict(d, L=lat2(d["abc"], d["ang"][2])) if what == "val" else None))
    REFS = References(full)
    with Pool(w) as pool: out = pool.map(one, range(len(QUERY)), chunksize=4)
    pickle.dump(out, open(ROOT / f"outputs/2.08/transfer_{what}{tag}.pkl", "wb")); k = [len(o["refs"]) for o in out]
    print(what, len(out), "crystals; matching references: median", np.median(k), "none for", sum(q == 0 for q in k), "| truth on our sites for", sum(o["truth"] is not None for o in out))
