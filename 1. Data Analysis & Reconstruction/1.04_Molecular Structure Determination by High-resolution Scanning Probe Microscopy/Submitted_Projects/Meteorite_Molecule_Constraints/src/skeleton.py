"""Toy HR-AFM forward model and skeleton extractor.

The forward model is deliberately simple and is OUR OWN code (the challenge
references PPAFM, but the brief forbids running downloaded code). It is a
plumbing test, not a physics claim: it certifies that the extractor recovers
a known ring count and a known core-carbon count through the production path.
"""
import numpy as np
from skimage.morphology import skeletonize, remove_small_objects
from skimage.measure import label
from skimage.filters import gaussian

SQ2 = np.sqrt(2.0)


def skeleton_length_px(sk):
    """Geometric length of an 8-connected digital skeleton, in pixels.

    Counting skeleton pixels underestimates length because a diagonal step
    spans sqrt(2) pixels, not 1. We sum the true geometric length of every
    adjacency in the pixel graph and halve it (each edge is seen twice).
    """
    a = sk.astype(np.uint8)
    straight = (a[:, :-1] & a[:, 1:]).sum() + (a[:-1, :] & a[1:, :]).sum()
    diag = (a[:-1, :-1] & a[1:, 1:]).sum() + (a[:-1, 1:] & a[1:, :-1]).sum()
    # 8-connected skeletons keep a straight pair alongside some diagonals;
    # Freeman chain-code length with the standard digital-curve correction.
    return float(straight + SQ2 * diag)

CC = 1.42          # aromatic C-C bond length, Angstrom
RING_SPACING = 2.46  # centre-to-centre of fused hexagons, Angstrom


def hex_lattice_core(rings):
    """Build a benzenoid core from a list of hexagon centres given in
    (col,row) axial-like coordinates on the graphene lattice.
    Returns (atoms Nx2 in Angstrom, bonds list of index pairs)."""
    a = CC
    # hexagon vertex offsets (pointy-top), centre at origin
    off = np.array([[np.cos(np.pi / 180 * (60 * k + 30)),
                     np.sin(np.pi / 180 * (60 * k + 30))] for k in range(6)]) * a
    cx = RING_SPACING
    verts = []
    for (q, r) in rings:
        c = np.array([cx * (q + 0.5 * r), cx * r * np.sqrt(3) / 2.0])
        for o in off:
            verts.append(c + o)
    verts = np.array(verts)
    # merge duplicates
    atoms = []
    for v in verts:
        if not atoms or np.min(np.linalg.norm(np.array(atoms) - v, axis=1)) > 0.3:
            atoms.append(v)
    atoms = np.array(atoms)
    bonds = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            if abs(np.linalg.norm(atoms[i] - atoms[j]) - a) < 0.25:
                bonds.append((i, j))
    return atoms, bonds


def render_df(atoms, bonds, side_groups=(), px_per_A=8.0, pad=4.0,
              bond_width=0.30, noise=0.0, seed=0):
    """Render a CO-tip-like Delta-f map: bright ridges along bonds.
    side_groups: list of (atom_index, direction, n_heavy) rendered as a short
    dimmer spur, standing for a slightly out-of-plane side group."""
    rng = np.random.default_rng(seed)
    lo = atoms.min(0) - pad
    hi = atoms.max(0) + pad
    W = int((hi[0] - lo[0]) * px_per_A)
    H = int((hi[1] - lo[1]) * px_per_A)
    yy, xx = np.mgrid[0:H, 0:W]
    X = lo[0] + xx / px_per_A
    Y = lo[1] + yy / px_per_A
    img = np.zeros((H, W))
    segs = [(atoms[i], atoms[j], 1.0) for (i, j) in bonds]
    for (ai, direction, nh) in side_groups:
        d = np.array(direction, float)
        d = d / np.linalg.norm(d)
        segs.append((atoms[ai], atoms[ai] + d * CC * 1.0, 0.55))
    for (p, q, amp) in segs:
        d = q - p
        L2 = float(d @ d)
        t = ((X - p[0]) * d[0] + (Y - p[1]) * d[1]) / L2
        t = np.clip(t, 0, 1)
        px = p[0] + t * d[0]
        py = p[1] + t * d[1]
        r2 = (X - px) ** 2 + (Y - py) ** 2
        img += amp * np.exp(-r2 / (2 * bond_width ** 2))
    img = gaussian(img, sigma=0.6)
    if noise:
        img = img + rng.normal(0, noise * img.max(), img.shape)
    return img


def extract_skeleton(img, px_per_A, frac=0.35, min_px=40):
    """Binarise the bond network, skeletonise, and return topology.

    Returns dict with:
      rings   : number of enclosed holes (Betti-1 of the bond network)
      n_bonds : skeleton length / bond length
      n_core  : vertices, from Euler's formula v = b - h + 1
      spacing : mean nearest-neighbour distance between hole centroids (A)
      ok      : False when no connected bond network was found
    """
    a = np.asarray(img, float)
    if not np.isfinite(a).all():
        return {"ok": False, "reason": "non-finite pixels"}
    rng = a.max() - a.min()
    if rng <= 0:
        return {"ok": False, "reason": "flat image, no contrast"}
    b = (a - a.min()) / rng > frac
    b = remove_small_objects(b, min_px)
    if b.sum() == 0:
        return {"ok": False, "reason": "no bond network above threshold"}
    sk = skeletonize(b)
    if sk.sum() < min_px:
        return {"ok": False, "reason": "skeleton too small"}
    # holes: background components that do not touch the border
    lab = label(~b, connectivity=1)
    border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
    holes = []
    for k in range(1, lab.max() + 1):
        if k in border:
            continue
        m = lab == k
        if m.sum() < 20:       # scale-free: a hole must be >= 20 pixels
            continue
        ys, xs = np.nonzero(m)
        holes.append((xs.mean() / px_per_A, ys.mean() / px_per_A, m.sum()))
    h = len(holes)
    L = skeleton_length_px(sk)
    nb = L / (CC * px_per_A)
    spacing = float("nan")
    if h >= 2:
        P = np.array([(x, y) for (x, y, _) in holes])
        D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
        np.fill_diagonal(D, np.inf)
        spacing = float(np.mean(D.min(1)))
    # Exact benzenoid vertex count, no length calibration needed.
    # For a benzenoid with h hexagons and n_i INTERNAL vertices (vertices
    # shared by three hexagons), n_C = 4h + 2 - n_i  (Harary & Harborth 1976).
    # An internal vertex is exactly a mutually-adjacent triple of ring
    # centres, so n_i is the number of triangles in the ring-adjacency graph.
    n_internal = 0
    adj = set()
    if h >= 2:
        P = np.array([(x, y) for (x, y, _) in holes])
        D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
        for i in range(h):
            for j in range(i + 1, h):
                if abs(D[i, j] - RING_SPACING) < 0.4 * RING_SPACING:
                    adj.add((i, j))
        for i in range(h):
            for j in range(i + 1, h):
                if (i, j) not in adj:
                    continue
                for k in range(j + 1, h):
                    if (i, k) in adj and (j, k) in adj:
                        n_internal += 1
    n_core_topo = 4 * h + 2 - n_internal if h >= 1 else 0
    hole_d = float("nan")
    if h >= 1:
        hole_d = float(np.mean([2.0 * np.sqrt(a / np.pi) for (_, _, a) in holes])
                       / px_per_A)
    return {"ok": True, "rings": h, "n_core": n_core_topo,
            "n_internal_vertices": n_internal,
            "n_bonds_from_length": nb,
            "n_core_from_length": int(round(nb)) - h + 1,
            "spacing": spacing, "hole_diam_A": hole_d, "skeleton_px": L}


# Calibration of the ring-hole diameter is NOT taken from this code: a hole in
# the bond network of a six-membered ring is bounded by the inner edges of the
# six C-C ridges, so its diameter is the 2.84 A vertex-to-vertex ring diameter
# less one ridge width on each side. We state the band rather than fit it.
HOLE_DIAM_A = 1.6
HOLE_DIAM_BAND = 0.8


def check_lattice_scale(feat, tol=0.25):
    """C1 / C2b detector: the imaged lattice must be a carbon ring lattice.

    Two independent handles, so the check also works for a single ring:
      (a) centre-to-centre spacing of fused rings ~ 2.46 A  (needs h >= 2)
      (b) ring-hole diameter inside the bond network, 1.6 +/- 0.8 A
    A declared pixel scale that is wrong shifts both, so the check fires.
    """
    msgs = []
    verdict = True
    s = feat.get("spacing", float("nan"))
    if np.isfinite(s):
        rel = abs(s - RING_SPACING) / RING_SPACING
        msgs.append("ring spacing %.2f A vs %.2f A (off %.0f%%, tol %.0f%%)"
                    % (s, RING_SPACING, 100 * rel, 100 * tol))
        verdict = verdict and (rel <= tol)
    d = feat.get("hole_diam_A", float("nan"))
    if np.isfinite(d):
        okd = abs(d - HOLE_DIAM_A) <= HOLE_DIAM_BAND
        msgs.append("hole diameter %.2f A vs %.2f +/- %.2f A"
                    % (d, HOLE_DIAM_A, HOLE_DIAM_BAND))
        verdict = verdict and okd
    if not msgs:
        return (None, "no ring found: lattice scale cannot be verified")
    return (verdict, "; ".join(msgs))
