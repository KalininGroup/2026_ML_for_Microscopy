"""Quality-controlled loader for the Challenge 2.2 STEM coordinates (3DStack13-1-coord.npy).

Implements the team's quality-control rules (Elena Polyakova, Report 2, 15 Dec 2026):
  1. Crystal check: a carbon atom passes if it sits in three closed 6-rings and all its
     first and second neighbours do too.
  2. Frame limits: frames 1-6 whole frame, frames 7-32 only atoms that pass, frames 33-50 not pooled.
  3. Heavy atoms: anchors only = same place (within 0.6 A) and same number of bonded
     neighbours for at least 3 frames in a row; a sighting is "confirmed" after two earlier frames.
and classifies every heavy-atom sighting by site (SiC3, SiC4, edge, pair, cluster, other).

Naming convention: bright atoms are "heavy atoms (identity unverified)". Site labels such as
"SiC3" describe the geometry (3 carbon neighbours), not a verified element.

Frames are numbered 1..50 (file keys 0..49). Pixel size 0.157 A/px (8.0 nm field of view).
"""
from __future__ import annotations

import io
import pickle
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PX_A = 0.157  # A per pixel (median C-C 9.06 px = 1.42 A); awaiting organizer confirmation


@dataclass
class QCParams:
    px_A: float = PX_A
    cut_CC_A: float = 1.80      # C-C bond (graphene 1.42 A; first non-bond 2.46 A)
    cut_HC_A: float = 2.15      # heavy-C bond (projected SiC3 ~1.6 A, SiC4 ~1.85 A)
    cut_HH_A: float = 2.60      # heavy-heavy bond (median pair 2.15 A)
    track_link_A: float = 0.75   # frame-to-frame linking radius (gives 581 tracks, 398 single-frame; Elena: 569, 385)
    anchor_move_A: float = 0.60  # max displacement between consecutive frames for "same place"
    anchor_coord: str = 'n_C'    # 'n_C' (carbon neighbours) or 'total' (carbon + heavy) must stay constant
    anchor_min_frames: int = 3
    min_HC_A: float = 1.30       # a C closer than this to a heavy atom is a duplicate/overlap detection
    strict_SiC3_A: tuple = (1.35, 1.95)  # all 3 C distances inside this window -> site_strict = 'SiC3'
    strict_SiC4_A: tuple = (1.65, 2.10)  # all 4 C distances inside this window -> site_strict = 'SiC4'
    whole_frames: tuple = (1, 6)   # inclusive
    patch_frames: tuple = (7, 32)  # inclusive; frames after this are not pooled


# --------------------------------------------------------------------------- safe loading
_ALLOWED = {('numpy', 'ndarray'), ('numpy.core.multiarray', '_reconstruct'),
            ('numpy._core.multiarray', '_reconstruct'), ('_codecs', 'encode'), ('numpy', 'dtype')}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f'blocked global in coord.npy: {module}.{name}')
        if module == 'numpy.core.multiarray':
            try:
                import numpy._core.multiarray  # noqa: F401  (numpy >= 2)
                module = 'numpy._core.multiarray'
            except ImportError:
                pass
        return super().find_class(module, name)


def load_coords(path: str) -> dict[int, np.ndarray]:
    """Load coord.npy without allow_pickle: only numpy array reconstruction is permitted.
    Returns {frame (1..50): array (N, 3) = row_px, col_px, class (0 = C, 1 = heavy)}."""
    raw = open(path, 'rb').read()
    if raw[:6] != b'\x93NUMPY':
        raise ValueError('not a .npy file')
    major = raw[6]
    hlen = int.from_bytes(raw[8:10], 'little') if major == 1 else int.from_bytes(raw[8:12], 'little')
    start = (10 if major == 1 else 12) + hlen
    obj = _SafeUnpickler(io.BytesIO(raw[start:]), encoding='latin1').load()
    d = obj[()] if isinstance(obj, np.ndarray) else obj
    return {int(k) + 1: np.asarray(d[k], float) for k in sorted(d.keys())}


# --------------------------------------------------------------------------- per-frame graph
def _bonds(xy_A: np.ndarray, cls: np.ndarray, p: QCParams):
    t = cKDTree(xy_A)
    pairs = t.query_pairs(max(p.cut_CC_A, p.cut_HC_A, p.cut_HH_A), output_type='ndarray')
    if len(pairs) == 0:
        return pairs, np.zeros(0)
    d = np.linalg.norm(xy_A[pairs[:, 0]] - xy_A[pairs[:, 1]], axis=1)
    nh = cls[pairs[:, 0]] + cls[pairs[:, 1]]          # 0 = C-C, 1 = heavy-C, 2 = heavy-heavy
    cut = np.choose(nh, [p.cut_CC_A, p.cut_HC_A, p.cut_HH_A])
    keep = d <= cut
    return pairs[keep], d[keep]


def _six_rings(n: int, adj: list[set]) -> list[tuple]:
    """All simple 6-cycles (each once)."""
    rings = set()
    for a in range(n):
        for b in adj[a]:
            if b <= a:
                continue
            # paths a-b-c-d-e-f-a with all vertices > a (a is the smallest)
            for c in adj[b]:
                if c <= a or c == b:
                    continue
                for d_ in adj[c]:
                    if d_ <= a or d_ in (b,):
                        continue
                    for e in adj[d_]:
                        if e <= a or e in (b, c):
                            continue
                        for f in adj[e]:
                            if f <= a or f in (b, c, d_) or a not in adj[f]:
                                continue
                            cyc = (a, b, c, d_, e, f)
                            rings.add(tuple(sorted(cyc)))
    return sorted(rings)


def analyse_frame(frame: int, arr: np.ndarray, p: QCParams):
    rc = arr[:, :2]
    cls = arr[:, 2].astype(int)
    xy = rc * p.px_A
    n = len(arr)
    pairs, dist = _bonds(xy, cls, p)
    adj = [set() for _ in range(n)]
    for i, j in pairs:
        adj[i].add(j); adj[j].add(i)
    rings = _six_rings(n, adj)
    nr = np.zeros(n, int)
    for r in rings:
        nr[list(r)] += 1
    ok = nr == 3
    # first + second neighbours must also sit in three 6-rings
    passes = np.zeros(n, bool)
    for i in np.where(ok & (cls == 0))[0]:
        first = adj[i]
        second = set().union(*(adj[j] for j in first)) - {i}
        passes[i] = all(ok[j] for j in first | second)
    nC = np.array([sum(cls[j] == 0 for j in adj[i]) for i in range(n)])
    nH = np.array([sum(cls[j] == 1 for j in adj[i]) for i in range(n)])
    atoms = pd.DataFrame(dict(frame=frame, idx=np.arange(n), row_px=rc[:, 0], col_px=rc[:, 1],
                              x_A=xy[:, 1], y_A=xy[:, 0], cls=cls, n_C=nC, n_heavy=nH,
                              n_rings6=nr, crystal_pass=passes))
    bonds = pd.DataFrame(dict(frame=frame, i=pairs[:, 0] if len(pairs) else [],
                              j=pairs[:, 1] if len(pairs) else [], d_A=dist))
    return atoms, bonds, adj


# --------------------------------------------------------------------------- heavy atoms
def _heavy_components(h_idx, adj, cls):
    """Connected heavy-heavy components: {atom idx: component size}."""
    size = {}
    seen = set()
    for s in h_idx:
        if s in seen:
            continue
        comp, stack = [], [s]
        seen.add(s)
        while stack:
            u = stack.pop(); comp.append(u)
            for v in adj[u]:
                if cls[v] == 1 and v not in seen:
                    seen.add(v); stack.append(v)
        for u in comp:
            size[u] = len(comp)
    return size


def classify_site(n_C: int, cluster_size: int) -> str:
    if cluster_size >= 3:
        return 'cluster'
    if cluster_size == 2:
        return 'pair'
    return {3: 'SiC3', 4: 'SiC4'}.get(n_C, 'edge' if n_C <= 2 else 'other')


def strict_site(site: str, dC: list, p: QCParams) -> str:
    """'SiC3' / 'SiC4' only when no C overlaps and all C distances sit in the expected window;
    otherwise the plain site with a '?' (e.g. 'SiC4?')."""
    win = {'SiC3': p.strict_SiC3_A, 'SiC4': p.strict_SiC4_A}.get(site)
    if win is None:
        return site
    ok = len(dC) > 0 and dC[0] >= p.min_HC_A and all(win[0] <= d <= win[1] for d in dC)
    return site if ok else site + '?'


def _track(heavy: pd.DataFrame, p: QCParams) -> pd.DataFrame:
    """Frame-to-frame tracking by mutual nearest neighbour within anchor_move_A."""
    heavy = heavy.sort_values(['frame', 'idx']).copy()
    heavy['track'] = -1
    next_id = 0
    prev = None
    for f, g in heavy.groupby('frame', sort=True):
        ids = np.full(len(g), -1)
        if prev is not None and len(prev) and (prev['frame'].iloc[0] == f - 1):
            P = prev[['x_A', 'y_A']].to_numpy(); Q = g[['x_A', 'y_A']].to_numpy()
            dq, iq = cKDTree(P).query(Q)
            dp, ip = cKDTree(Q).query(P)
            for k in range(len(g)):
                if dq[k] <= p.track_link_A and ip[iq[k]] == k:
                    ids[k] = prev['track'].iloc[iq[k]]
        for k in range(len(g)):
            if ids[k] < 0:
                ids[k] = next_id; next_id += 1
        heavy.loc[g.index, 'track'] = ids
        prev = heavy.loc[g.index]
    return heavy


def _anchors(heavy: pd.DataFrame, p: QCParams) -> pd.DataFrame:
    """Anchor = run of >= anchor_min_frames consecutive sightings of one track with constant
    coordination (p.anchor_coord) and each position within anchor_move_A of the previous frame."""
    heavy = heavy.copy()
    heavy['anchor_id'] = -1
    heavy['run_pos'] = 0          # 1-based position inside the stable run
    heavy['coord'] = heavy['n_C'] if p.anchor_coord == 'n_C' else heavy['n_C'] + heavy['n_heavy']
    aid = 0
    for _, g in heavy.sort_values('frame').groupby('track'):
        rows = list(g.index)
        start = 0
        while start < len(rows):
            end = start + 1
            while end < len(rows):
                r, q = heavy.loc[rows[end]], heavy.loc[rows[end - 1]]
                if (r.frame != q.frame + 1 or r.coord != q.coord or
                        np.hypot(r.x_A - q.x_A, r.y_A - q.y_A) > p.anchor_move_A):
                    break
                end += 1
            run = rows[start:end]
            if len(run) >= p.anchor_min_frames:
                heavy.loc[run, 'anchor_id'] = aid
                heavy.loc[run, 'run_pos'] = np.arange(1, len(run) + 1)
                aid += 1
            start = end
    heavy['is_anchor'] = heavy['anchor_id'] >= 0
    heavy['anchor_confirmed'] = heavy['run_pos'] >= p.anchor_min_frames
    return heavy


# --------------------------------------------------------------------------- main entry
def frame_zone(frame: int, p: QCParams) -> str:
    if p.whole_frames[0] <= frame <= p.whole_frames[1]:
        return 'whole'
    if p.patch_frames[0] <= frame <= p.patch_frames[1]:
        return 'patch'
    return 'excluded'


def build_tables(path: str, p: QCParams | None = None):
    """Returns (atoms, heavy, bonds, frames) pandas DataFrames.

    atoms : one row per atom and frame, with crystal_pass and use_lattice
    heavy : one row per heavy-atom sighting, with site class, neighbour distances, track and anchor flags
    bonds : one row per bond, with types and use_geometry (both ends usable)
    frames: per-frame summary (crystal fraction, counts)
    """
    p = p or QCParams()
    data = load_coords(path)
    A, B, H = [], [], []
    for f, arr in data.items():
        atoms, bonds, adj = analyse_frame(f, arr, p)
        atoms['zone'] = frame_zone(f, p)
        cls = atoms['cls'].to_numpy()
        h_idx = list(np.where(cls == 1)[0])
        csize = _heavy_components(h_idx, adj, cls)
        xy = atoms[['x_A', 'y_A']].to_numpy()
        for i in h_idx:
            nbC = sorted(j for j in adj[i] if cls[j] == 0)
            dC = sorted(float(np.linalg.norm(xy[i] - xy[j])) for j in nbC)
            H.append(dict(frame=f, idx=i, x_A=xy[i, 0], y_A=xy[i, 1],
                          n_C=len(nbC), n_heavy=int(atoms.n_heavy[i]), cluster_size=csize[i],
                          site=classify_site(len(nbC), csize[i]),
                          dHC_mean_A=float(np.mean(dC)) if dC else np.nan,
                          dHC_A=';'.join(f'{x:.4f}' for x in dC),
                          dHC_min_A=dC[0] if dC else np.nan,
                          overlap=bool(dC) and dC[0] < p.min_HC_A,
                          site_strict=strict_site(classify_site(len(nbC), csize[i]), dC, p),
                          nbrs_crystal_pass=bool(nbC) and bool(atoms.crystal_pass[nbC].all()),
                          zone=frame_zone(f, p)))
        A.append(atoms)
        if len(bonds):
            ci, cj = cls[bonds.i], cls[bonds.j]
            bonds['type'] = np.choose(ci + cj, ['C-C', 'heavy-C', 'heavy-heavy'])
            bonds['both_pass'] = atoms.crystal_pass.to_numpy()[bonds.i] & atoms.crystal_pass.to_numpy()[bonds.j]
            B.append(bonds)
    atoms = pd.concat(A, ignore_index=True)
    bonds = pd.concat(B, ignore_index=True)
    heavy = _anchors(_track(pd.DataFrame(H), p), p)

    whole = atoms.zone == 'whole'
    atoms['use_lattice'] = (atoms.cls == 0) & atoms.crystal_pass & (atoms.zone != 'excluded')
    zone_b = bonds.frame.map(lambda f: frame_zone(f, p))
    bonds['use_geometry'] = (bonds.type == 'C-C') & bonds.both_pass & (zone_b != 'excluded')
    heavy['use_geometry'] = heavy.is_anchor & (heavy.zone != 'excluded') & ~heavy.overlap

    # frame summary. "interior" C = 3 bonded neighbours (a proxy for "away from holes")
    C = atoms[atoms.cls == 0]
    interior = C[(C.n_C + C.n_heavy) >= 3]
    frames = pd.DataFrame(dict(
        n_C=C.groupby('frame').size(),
        n_heavy=atoms[atoms.cls == 1].groupby('frame').size(),
        n_C_pass=C.groupby('frame').crystal_pass.sum(),
        crystal_frac_all=C.groupby('frame').crystal_pass.mean(),
        crystal_frac_interior=interior.groupby('frame').crystal_pass.mean(),
    )).reset_index().rename(columns={'index': 'frame'})
    frames['zone'] = frames.frame.map(lambda f: frame_zone(f, p))
    frames.attrs['params'] = asdict(p)
    return atoms, heavy, bonds, frames
