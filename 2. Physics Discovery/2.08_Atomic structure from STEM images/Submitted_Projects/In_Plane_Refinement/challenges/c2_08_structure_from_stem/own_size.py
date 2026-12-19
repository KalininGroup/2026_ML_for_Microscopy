"""Position error with the error on the cell size left in: python own_size.py FILE.csv.zip
pymatgen's matcher, which the leaderboard uses, compares fractional coordinates on one common cell, so a wrong cell size costs nothing, and scale=False does not change that.
Here each structure keeps its own cell: our cell is laid on the true one (best rotation, mirror and shift) and the distances are taken in A over the
atoms of one cell. Both layers are put together first, so the empty space does not enter. Only the crystals matched with the leaderboard's
tolerances are used (get_rms_dist: right element on each site; the leaderboard itself calls the looser get_rms_anonymous, which counts the same ones)."""
import csv, io, itertools, sys, zipfile
import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from scipy.optimize import linear_sum_assignment

MAPS = [np.array(m).reshape(2, 2) for m in itertools.product((-2, -1, 0, 1, 2), repeat=4) if abs(m[0] * m[3] - m[1] * m[2]) == 1]


def layer(s):
    """Cell in the plane, fractional x and y, height in A with the layer in one piece, elements."""
    z = s.frac_coords[:, 2] % 1; o = np.sort(z); k = np.argmax(np.diff(np.r_[o, o[0] + 1])); z = (z - o[(k + 1) % len(o)] + 1e-6) % 1
    return s.lattice.matrix[:2, :2], s.frac_coords[:, :2], z * s.lattice.c, np.array([q.specie.symbol for q in s])


def own_size(p, t):
    """RMS distance (A): total, in the plane, in height. None if the two cells do not hold the same atoms."""
    (A, f, z, e), (B, g, w, k) = layer(p), layer(t)
    if sorted(e) != sorted(k): return None
    best = None
    for M in MAPS:
        C = M @ A; u, _, v = np.linalg.svd(C.T @ B); C = C @ u @ v
        if np.linalg.norm(C - B, axis=1).max() > .3 * np.linalg.norm(B, axis=1).min(): continue
        h = f @ np.linalg.inv(M)
        for up, (i0, j0) in itertools.product((1, -1), [(i, j) for i in range(len(e)) for j in range(len(k)) if e[i] == k[j]]):
            a, b = g - g[j0], h - h[i0]; a = a - np.round(a)
            n = a[:, None] - b[None]; n = np.round(n); x = (b[None] + n) @ C - (a @ B)[:, None]; y = up * (z - z[i0])[None] - (w - w[j0])[:, None]
            for _ in range(3):                     # assignment and best shift in turn
                cost = (x ** 2).sum(2) + y ** 2 + 1e6 * (k[:, None] != e[None]); r, c = linear_sum_assignment(cost); x = x - x[r, c].mean(0); y = y - y[r, c].mean()
            d = (x[r, c] ** 2).sum(1), y[r, c] ** 2; q = tuple(float(np.sqrt(v.mean())) for v in (d[0] + d[1], *d))
            if best is None or q < best: best = q
    return best


if __name__ == "__main__":
    with zipfile.ZipFile(sys.argv[1]) as z: rows = list(csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode())))
    pairs = [tuple(Structure.from_str(q[k].replace("\\n", "\n"), fmt="poscar") for k in ("prediction", "target")) for q in rows]
    for s in (True, False):
        m = StructureMatcher(stol=.5, angle_tol=10, ltol=.3, scale=s); r = [m.get_rms_dist(*q) for q in pairs]
        v = np.array([x[0] * (t.volume / len(t)) ** (1 / 3) if x else np.nan for x, (_, t) in zip(r, pairs)]); ok = ~np.isnan(v)
        print(f"matcher with the leaderboard's tolerances, scale={s}: matched {ok.sum()}, mean {v[ok].mean():.4f}, median {np.median(v[ok]):.4f} A, below .1 A: {(v[ok] < .1).sum()}")
        if s: ref, use = v, ok
    q = [own_size(*x) if u else None for x, u in zip(pairs, use)]; has = np.array([x is not None for x in q]); o = np.array([x or (np.nan,) * 3 for x in q])
    print(f"same crystals for both measures: {has.sum()} of {use.sum()}; matcher on them {ref[has].mean():.4f} A")
    print("each structure in its own cell: mean %.4f A (in the plane %.4f, height %.4f), median %.4f A (%.4f, %.4f), below .1 A: %d" % (*o[has].mean(0), *np.median(o[has], 0), (o[has, 0] < .1).sum()))
    print(f"   below .1 A for the matcher on the same crystals: {(ref[has] < .1).sum()}")
    tight = StructureMatcher(stol=.5, angle_tol=10, ltol=.05)          # sides that differ by more than 5 % are no longer exchanged
    for i in np.flatnonzero(has & (o[:, 0] - ref > .1) & (ref < .1)):
        x = tight.get_rms_dist(*pairs[i]); t = pairs[i][1]; print(f"   good only for the matcher: {rows[i]['id']}  {ref[i]:.3f} -> {o[i, 0]:.3f} A; sides {t.lattice.a:.2f}, {t.lattice.b:.2f} A; its matcher with 5 % tolerance on the sides: " + (f"{x[0] * (t.volume / len(t)) ** (1 / 3):.3f} A" if x else "no match"))
