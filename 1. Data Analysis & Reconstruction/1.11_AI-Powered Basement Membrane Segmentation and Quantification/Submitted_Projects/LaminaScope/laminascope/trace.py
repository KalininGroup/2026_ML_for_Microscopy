"""From a mask (painted or predicted) to ordered centre lines.

A mask says roughly where the basal lamina runs. Here it is thinned to a one-pixel skeleton, the skeleton is
turned into a graph (branches meeting at junctions), noise spurs are pruned, and every remaining branch
becomes a smooth, evenly sampled path with a position in nanometres along the membrane. All measurements
are made along these paths, on the original image, never on the mask itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse import csgraph

from .config import Params

# ----------------------------------------------------------------------------------------------
# Thinning (Zhang-Suen, table driven)
# ----------------------------------------------------------------------------------------------
# neighbour order P2..P9 = N, NE, E, SE, S, SW, W, NW ; bit i of the code is neighbour i
_NB = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def _thinning_tables():
    t1 = np.zeros(256, bool)
    t2 = np.zeros(256, bool)
    for code in range(256):
        p = [(code >> i) & 1 for i in range(8)]
        b = sum(p)
        a = sum((p[i] == 0 and p[(i + 1) % 8] == 1) for i in range(8))
        if 2 <= b <= 6 and a == 1:
            n, e, s, w = p[0], p[2], p[4], p[6]
            t1[code] = (n * e * s == 0) and (e * s * w == 0)
            t2[code] = (n * e * w == 0) and (n * s * w == 0)
    return t1, t2


_T1, _T2 = _thinning_tables()
_CODE_KERNEL = np.zeros((3, 3), np.uint8)
for _i, (_dy, _dx) in enumerate(_NB):
    _CODE_KERNEL[1 + _dy, 1 + _dx] = 1 << _i


def _codes(img: np.ndarray) -> np.ndarray:
    # correlate places kernel[1+dy, 1+dx] on the neighbour at (y+dy, x+dx)
    return ndi.correlate(img, _CODE_KERNEL, mode="constant", cval=0)


def skeletonize(mask: np.ndarray) -> np.ndarray:
    """One-pixel-wide skeleton of a binary mask (bool in, bool out)."""
    mask = np.asarray(mask, bool)
    out = np.zeros(mask.shape, bool)
    if not mask.any():
        return out
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    img = np.pad(mask[y0:y1, x0:x1], 1).astype(np.uint8)
    while True:
        changed = False
        for table in (_T1, _T2):
            kill = table[_codes(img)] & (img > 0)
            if kill.any():
                img[kill] = 0
                changed = True
        if not changed:
            break
    out[y0:y1, x0:x1] = img[1:-1, 1:-1] > 0
    return out


# ----------------------------------------------------------------------------------------------
# Skeleton -> graph of ordered branches
# ----------------------------------------------------------------------------------------------
def _pixel_graph(skel: np.ndarray):
    """Sparse adjacency between skeleton pixels. A diagonal link is dropped when the two pixels are
    already joined through a shared 4-neighbour, so staircase corners do not look like junctions."""
    ys, xs = np.nonzero(skel)
    n = len(ys)
    idx = -np.ones(skel.shape, np.int64)
    idx[ys, xs] = np.arange(n)
    H, W = skel.shape
    rows, cols = [], []

    def link(dy, dx, diagonal):
        ya, xa = ys + dy, xs + dx
        ok = (ya >= 0) & (ya < H) & (xa >= 0) & (xa < W)
        a = np.nonzero(ok)[0]
        tgt = idx[ya[a], xa[a]]
        keep = tgt >= 0
        a, tgt = a[keep], tgt[keep]
        if diagonal and len(a):
            shared = skel[ys[a] + dy, xs[a]] | skel[ys[a], xs[a] + dx]
            a, tgt = a[~shared], tgt[~shared]
        rows.append(a)
        cols.append(tgt)

    link(0, 1, False)
    link(1, 0, False)
    link(1, 1, True)
    link(1, -1, True)
    r = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    adj = sparse.coo_matrix((np.ones(len(r), np.uint8), (r, c)), shape=(n, n))
    adj = (adj + adj.T).tocsr()
    return ys, xs, adj


def _order_chain(nodes: np.ndarray, adj) -> tuple[list[int], bool]:
    """Walk a set of pixels that form a simple chain (or closed loop) and return them in order."""
    node_set = set(int(v) for v in nodes)
    nbrs = {}
    for v in node_set:
        row = adj.indices[adj.indptr[v]:adj.indptr[v + 1]]
        nbrs[v] = [int(u) for u in row if int(u) in node_set]
    ends = [v for v, nb in nbrs.items() if len(nb) <= 1]
    closed = len(ends) == 0
    start = ends[0] if ends else next(iter(node_set))
    order, seen, cur = [start], {start}, start
    while True:
        nxt = [u for u in nbrs[cur] if u not in seen]
        if not nxt:
            break
        cur = nxt[0]
        order.append(cur)
        seen.add(cur)
    return order, closed


def skeleton_graph(skel: np.ndarray) -> nx.MultiGraph:
    """Graph whose edges are skeleton branches (``pts``: ordered (y, x) pixel coordinates from u to v)."""
    g = nx.MultiGraph()
    ys, xs, adj = _pixel_graph(skel)
    n = len(ys)
    if n == 0:
        return g
    deg = np.asarray(adj.sum(1)).ravel()
    is_j = deg >= 3
    # junction pixels that touch each other form one junction
    jn = np.nonzero(is_j)[0]
    j_label = -np.ones(n, np.int64)
    if len(jn):
        sub = adj[jn][:, jn]
        ncomp, lab = csgraph.connected_components(sub, directed=False)
        j_label[jn] = lab
        for k in range(ncomp):
            m = jn[lab == k]
            g.add_node(("J", k), pos=(float(ys[m].mean()), float(xs[m].mean())), kind="junction")
    # branches: what is left when the junction pixels are taken out
    br = np.nonzero(~is_j)[0]
    if len(br) == 0:
        return g
    sub = adj[br][:, br]
    ncomp, lab = csgraph.connected_components(sub, directed=False)
    order_by_comp = np.argsort(lab, kind="stable")
    bounds = np.searchsorted(lab[order_by_comp], np.arange(ncomp + 1))
    e_count = 0
    for k in range(ncomp):
        members = br[order_by_comp[bounds[k]:bounds[k + 1]]]
        order, closed = _order_chain(members, adj)
        pts = np.stack([ys[order], xs[order]], 1).astype(np.float64)
        ends = []
        for which, v in ((0, order[0]), (1, order[-1])):
            row = adj.indices[adj.indptr[v]:adj.indptr[v + 1]]
            js = sorted({int(j_label[u]) for u in row if j_label[u] >= 0})
            ends.append(js)
        if closed and not ends[0] and not ends[1]:
            node = ("E", e_count)
            e_count += 1
            g.add_node(node, pos=tuple(pts[0]), kind="loop")
            g.add_edge(node, node, pts=np.vstack([pts, pts[:1]]), closed=True)
            continue
        if len(order) == 1 and len(ends[0]) >= 2:
            # a single pixel bridging two junctions
            u, v = ("J", ends[0][0]), ("J", ends[0][1])
            g.add_edge(u, v, pts=np.vstack([g.nodes[u]["pos"], pts, g.nodes[v]["pos"]]), closed=False)
            continue
        nodes = []
        for which in (0, 1):
            js = ends[which]
            if which == 1 and len(order) == 1:
                js = [j for j in js if ("J", j) != nodes[0]] or []
            if js:
                nodes.append(("J", js[0]))
            else:
                node = ("E", e_count)
                e_count += 1
                g.add_node(node, pos=tuple(pts[0] if which == 0 else pts[-1]), kind="end")
                nodes.append(node)
        full = pts
        if nodes[0][0] == "J":
            full = np.vstack([g.nodes[nodes[0]]["pos"], full])
        if nodes[1][0] == "J":
            full = np.vstack([full, g.nodes[nodes[1]]["pos"]])
        g.add_edge(nodes[0], nodes[1], pts=full, closed=False)
    return g


def _length_px(pts: np.ndarray) -> float:
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0


def _oriented(g, u, v, k):
    """Points of edge (u, v, k) running from u to v."""
    pts = g.edges[u, v, k]["pts"]
    pu = np.asarray(g.nodes[u]["pos"])
    if u != v and np.hypot(*(pts[0] - pu)) > np.hypot(*(pts[-1] - pu)):
        pts = pts[::-1]
    return pts


def prune_and_merge(g: nx.MultiGraph, spur_px) -> nx.MultiGraph:
    """Remove short free-ending side branches at junctions, then join branches through nodes of degree two.

    ``spur_px`` is a function (y, x) -> minimum length in pixels a side branch needs to be kept.
    """
    g = g.copy()
    while True:
        removed = False
        for u, v, k, d in list(g.edges(keys=True, data=True)):
            if u == v or not g.has_edge(u, v, k):
                continue
            for free, other in ((u, v), (v, u)):
                if g.degree(free) == 1 and g.degree(other) >= 3 and other[0] == "J":
                    pos = g.nodes[other]["pos"]
                    if _length_px(d["pts"]) < spur_px(pos[0], pos[1]):
                        g.remove_edge(u, v, k)
                        g.remove_node(free)
                        removed = True
                    break
        merged = False
        for node in list(g.nodes):
            if node not in g or node[0] != "J" or g.degree(node) != 2:
                continue
            inc = list(g.edges(node, keys=True))
            if len(inc) != 2 or any(a == b for a, b, _ in inc):
                continue
            (a1, b1, k1), (a2, b2, k2) = inc
            o1 = b1 if a1 == node else a1
            o2 = b2 if a2 == node else a2
            p1 = _oriented(g, o1, node, k1) if o1 != node else g.edges[a1, b1, k1]["pts"]
            p2 = _oriented(g, node, o2, k2) if o2 != node else g.edges[a2, b2, k2]["pts"]
            pts = np.vstack([p1, p2[1:]])
            g.remove_node(node)
            g.add_edge(o1, o2, pts=pts, closed=(o1 == o2))
            merged = True
        if not removed and not merged:
            break
    return g


# ----------------------------------------------------------------------------------------------
# Smooth, evenly sampled paths
# ----------------------------------------------------------------------------------------------
@dataclass
class Path:
    id: int
    yx: np.ndarray                 # (N, 2) centre line in pixel coordinates (y, x)
    s_nm: np.ndarray               # (N,) position along the membrane
    normal: np.ndarray             # (N, 2) unit normal (y, x)
    half_width_nm: np.ndarray      # (N,) half width of the mask at this point (a hint, not a measurement)
    closed: bool = False
    nodes: tuple = (None, None)    # graph nodes at the two ends
    meta: dict = field(default_factory=dict)

    @property
    def length_nm(self) -> float:
        return float(self.s_nm[-1]) if len(self.s_nm) else 0.0

    @property
    def step_nm(self) -> float:
        return float(self.s_nm[1] - self.s_nm[0]) if len(self.s_nm) > 1 else 0.0


def path_step_nm(px_nm: float, p: Params) -> float:
    return p.path_step_nm if p.path_step_nm > 0 else float(np.clip(px_nm, 4.0, 16.0))


def resample_path(pts: np.ndarray, px_nm: float, step_nm: float, smooth_nm: float, closed: bool = False):
    """Evenly spaced, smoothed copy of a pixel chain. Returns (yx, s_nm, normal)."""
    pts = np.asarray(pts, np.float64)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-9])
    pts = pts[keep]
    seg = np.hypot(*np.diff(pts, axis=0).T)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = arc[-1]
    step_px = step_nm / px_nm
    n = max(int(round(total / step_px)) + 1, 2)
    t = np.linspace(0.0, total, n)
    yx = np.stack([np.interp(t, arc, pts[:, 0]), np.interp(t, arc, pts[:, 1])], 1)
    sigma = smooth_nm / step_nm
    if sigma > 0.3 and n > 4:
        mode = "wrap" if closed else "nearest"
        if closed:
            sm = ndi.gaussian_filter1d(yx[:-1], sigma, axis=0, mode=mode)
            yx = np.vstack([sm, sm[:1]])
        else:
            # keep the end points where they are: pad by reflection about the end point
            pad = int(min(4 * sigma + 1, n - 1))
            head = 2 * yx[0] - yx[pad:0:-1]
            tail = 2 * yx[-1] - yx[-2:-pad - 2:-1]
            ext = np.vstack([head, yx, tail])
            yx = ndi.gaussian_filter1d(ext, sigma, axis=0, mode="nearest")[pad:pad + n]
    d = np.gradient(yx, axis=0)
    norm = np.hypot(d[:, 0], d[:, 1])
    norm[norm < 1e-9] = 1.0
    tangent = d / norm[:, None]
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
    s_nm = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(yx, axis=0).T))]) * px_nm
    return yx, s_nm, normal


def clean_mask(mask: np.ndarray, px_nm: float, p: Params) -> np.ndarray:
    """Drop specks and close pin-holes so the skeleton does not sprout loops."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        return mask
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n:
        area = np.bincount(lab.ravel())
        small = area * px_nm * px_nm < p.min_object_nm2
        small[0] = False
        mask = mask & ~small[lab]
    holes = ndi.binary_fill_holes(mask) & ~mask
    if holes.any():
        hl, hn = ndi.label(holes)
        harea = np.bincount(hl.ravel())
        tiny = harea * px_nm * px_nm < 2500.0          # holes below ~50 x 50 nm are painting artefacts
        tiny[0] = False
        mask = mask | tiny[hl]
    return mask


def _extend_free_ends(pts: np.ndarray, mask: np.ndarray, dist: np.ndarray, nodes) -> np.ndarray:
    """Thinning eats about half a band width off every free end. Walk each free end straight on until the
    mask stops, so that the length of a trace and the size of a gap are those of the mask itself."""
    H, W = mask.shape
    pts = np.asarray(pts, np.float64)
    for which, node in ((0, nodes[0]), (1, nodes[1])):
        if node[0] != "E" or len(pts) < 3:
            continue
        end = pts[0] if which == 0 else pts[-1]
        back = pts[min(len(pts) - 1, 12)] if which == 0 else pts[max(0, len(pts) - 13)]
        v = end - back
        norm = np.hypot(*v)
        if norm < 1e-6:
            continue
        v /= norm
        yy = int(np.clip(round(end[0]), 0, H - 1))
        xx = int(np.clip(round(end[1]), 0, W - 1))
        limit = int(np.ceil(2.0 * dist[yy, xx])) + 2
        extra = []
        for k in range(1, limit + 1):
            q = end + v * k
            qy, qx = int(round(q[0])), int(round(q[1]))
            if not (0 <= qy < H and 0 <= qx < W) or not mask[qy, qx]:
                break
            extra.append(q)
        if extra:
            extra = np.asarray(extra)
            pts = np.vstack([extra[::-1], pts]) if which == 0 else np.vstack([pts, extra])
    return pts


@dataclass
class TraceResult:
    paths: list[Path]
    junctions: list[dict]          # {'yx': (y, x), 'degree': n, 'paths': [ids]}
    skeleton: np.ndarray
    mask: np.ndarray
    label: np.ndarray | None = None  # for every mask pixel, the id of the nearest path (-1 elsewhere)


def trace_mask(mask: np.ndarray, px_nm: float, p: Params | None = None) -> TraceResult:
    """Turn a mask into measured-ready paths."""
    p = p or Params()
    mask = clean_mask(mask, px_nm, p)
    skel = skeletonize(mask)
    if not skel.any():
        return TraceResult([], [], skel, mask, None)
    dist = ndi.distance_transform_edt(mask)

    def spur_px(y, x):
        yy = int(np.clip(round(y), 0, mask.shape[0] - 1))
        xx = int(np.clip(round(x), 0, mask.shape[1] - 1))
        width_nm = 2.0 * dist[yy, xx] * px_nm
        return max(p.prune_spur_factor * width_nm, p.prune_spur_min_nm) / px_nm

    g = prune_and_merge(skeleton_graph(skel), spur_px)
    step = path_step_nm(px_nm, p)
    paths: list[Path] = []
    node_paths: dict = {}
    H, W = mask.shape
    for u, v, k, d in g.edges(keys=True, data=True):
        pts = _oriented(g, u, v, k)            # run from node u to node v: the two ends are told apart by this later
        if _length_px(pts) * px_nm < p.min_trace_nm:
            continue
        closed = bool(d.get("closed", False))
        if not closed:
            pts = _extend_free_ends(pts, mask, dist, (u, v))
        yx, s_nm, normal = resample_path(pts, px_nm, step, p.path_smooth_nm, closed)
        if len(yx) < 5:
            continue
        hw = ndi.map_coordinates(dist, [np.clip(yx[:, 0], 0, H - 1), np.clip(yx[:, 1], 0, W - 1)], order=1) * px_nm
        hw = np.maximum(hw, px_nm)
        pid = len(paths)
        paths.append(Path(pid, yx, s_nm, normal, hw, closed, (u, v)))
        for node in {u, v}:
            node_paths.setdefault(node, []).append(pid)
    junctions = []
    for node, data in g.nodes(data=True):
        if node[0] == "J" and g.degree(node) >= 3:
            junctions.append({"yx": tuple(float(c) for c in data["pos"]), "degree": int(g.degree(node)),
                              "paths": sorted(node_paths.get(node, []))})
    label = None
    if paths:
        # every mask pixel belongs to the path whose centre line is nearest
        seed = -np.ones(mask.shape, np.int32)
        for pth in paths:
            yy = np.clip(np.round(pth.yx[:, 0]).astype(int), 0, H - 1)
            xx = np.clip(np.round(pth.yx[:, 1]).astype(int), 0, W - 1)
            seed[yy, xx] = pth.id
        _, (iy, ix) = ndi.distance_transform_edt(seed < 0, return_indices=True)
        label = np.where(mask, seed[iy, ix], -1).astype(np.int32)
    return TraceResult(paths, junctions, skel, mask, label)
