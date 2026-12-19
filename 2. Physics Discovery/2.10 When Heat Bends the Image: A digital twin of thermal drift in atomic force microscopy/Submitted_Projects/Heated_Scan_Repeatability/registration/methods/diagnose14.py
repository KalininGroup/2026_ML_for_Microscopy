"""Support checks on a frozen Study 13 height-only prediction summary.

Pure standard library. No data files, images, outcome values or material
names are read by corroborate(). Numbers in the returned report use
one-based frame labels. Relative displacements are in native (x, y) pixels.
"""
from math import hypot, inf, isfinite
from statistics import median


CHANNELS = ("full", "even", "odd")
MIN_CURVATURE_RATIO = 1./9.
MAX_LOOP_PX = 3.
PATH_TOLERANCE_PX = 4.
CONDITIONAL_LINK_ERROR_PX = 3.


def _minus(x, y):
    return x[0]-y[0], x[1]-y[1]


def _delta(points, ij):
    i, j = ij
    return _minus(points[j], points[i])


def _groups(n, edges):
    representative = list(range(n))
    for i, j in edges:
        a, b = representative[i], representative[j]
        representative = [a if k == b else k for k in representative]
    return [[i for i, g in enumerate(representative) if g == label]
            for label in sorted(set(representative))]


def _labels(groups):
    return [[i+1 for i in group] for group in groups]


def _union(boxes):
    """Exact union of rectangles with possibly different widths and heights."""
    boxes = [b for b in boxes if b[0] < b[1] and b[2] < b[3]]
    cuts = sorted({v for box in boxes for v in box[:2]})
    area = 0.
    for lo, hi in zip(cuts, cuts[1:]):
        top = -inf
        for y, z in sorted((c, d) for a, b, c, d in boxes if a < hi and b > lo):
            area += (hi-lo)*max(0., z-max(y, top))
            top = max(top, z)
    return area


def _distances(n, links, axis):
    """Upper bounds on p_j - p_i for all pairs by difference constraints."""
    matrix = [[0. if i == j else inf for j in range(n)] for i in range(n)]
    for (i, j), link in links.items():
        d = link["full"]["shift_px"][axis]
        matrix[i][j] = d+CONDITIONAL_LINK_ERROR_PX
        matrix[j][i] = -d+CONDITIONAL_LINK_ERROR_PX
    for k in range(n):
        for row in matrix:
            if not isfinite(row[k]):
                continue
            for j in range(n):
                row[j] = min(row[j], row[k]+matrix[k][j])
    return matrix


def _bounds(n, links, shape, pixel, velocity=None):
    """Conservative coverage bounds conditional on coordinatewise link accuracy."""
    h, w = shape
    x, y = [_distances(n, links, axis) for axis in (0, 1)]
    if any(m[k][k] < -1.e-7 for m in (x, y) for k in range(n)):
        return dict(feasible=False, reason="inconsistent_difference_constraints")
    components = []
    for group in _groups(n, links):
        guaranteed, possible = [], []
        for root in group:
            inner, outer = [], []
            for i in group:
                # Each admissible origin is in [-D_i,r, D_r,i]. Intersect
                # all possible rectangles per frame, then union the cores.
                dx, dy = (0., 0.) if velocity is None else (
                    .5*abs(velocity[i][0]), .5*abs(velocity[i][1]))
                inner.append((x[root][i]+dx, w-x[i][root]-dx,
                              y[root][i]+dy, h-y[i][root]-dy))
                outer.append((-x[i][root]-dx, w+x[root][i]+dx,
                              -y[i][root]-dy, h+y[root][i]+dy))
            guaranteed.append(_union(inner)*pixel[0]*pixel[1])
            possible.append(_union(outer)*pixel[0]*pixel[1])
        components.append(dict(frames=[i+1 for i in group],
                               lower_um2=max(guaranteed), upper_um2=min(possible)))
    # Relative offsets of different connected components are unconstrained.
    return dict(feasible=True, components=components,
                lower_um2=max(v["lower_um2"] for v in components),
                upper_um2=sum(v["upper_um2"] for v in components))


def _triangles(n, links):
    good, checks = [], []
    for i in range(n-2):
        keys = ((i, i+1), (i+1, i+2), (i, i+2))
        if not all(k in links for k in keys):
            continue
        ratios = [links[k][mode]["curvature_ratio"] for k in keys for mode in CHANNELS]
        closure = {}
        for mode in CHANNELS:
            a, b, c = [links[k][mode]["shift_px"] for k in keys]
            closure[mode] = hypot(a[0]+b[0]-c[0], a[1]+b[1]-c[1])
        passed = (min(ratios) >= MIN_CURVATURE_RATIO
                  and max(closure.values()) <= MAX_LOOP_PX)
        if passed:
            good.append(keys)
        checks.append(dict(first=i+1, closure_px=closure, weakest_curvature=min(ratios),
                           qualifies=passed))
    return good, checks


def _points(path, n, pixel):
    locations = path.get("origins_um", ())
    if len(locations) != n or any(len(x) != 2 or not all(map(isfinite, x)) for x in locations):
        return None
    return [(x/pixel[0], y/pixel[1]) for x, y in locations]


def _audit_path(points, accepted, links, loops):
    if points is None:
        return dict(status="missing_path", global_support=False)
    errors, supported = [], set()
    for triangle in loops:
        worst = max(abs(a-b) for k in triangle for channel in CHANNELS
                    for a, b in zip(_delta(points, k), links[k][channel]["shift_px"]))
        errors.append(dict(first=triangle[0][0]+1, worst_coordinate_px=worst))
        if worst <= PATH_TOLERANCE_PX:
            supported.update(triangle)
    groups = _groups(len(points), supported)
    eligible = len(groups) == 1 and bool(accepted)
    status = ("internally_supported" if eligible else
              "local_only" if supported else "no_corroborated_triplet")
    differences = [_minus(_delta(points, ij), link["full"]["shift_px"])
                   for ij, link in links.items()]
    steps = [_minus(b, a) for a, b in zip(points, points[1:])]
    net = _minus(points[-1], points[0])
    length = sum(hypot(*s) for s in steps)
    return dict(status=status, global_support=eligible, originally_issued=bool(accepted),
                supported_frames=_labels([group for group in groups if len(group) > 1]),
                triplet_checks=errors, triplets_supported=sum(
                    x["worst_coordinate_px"] <= PATH_TOLERANCE_PX for x in errors),
                net_over_travel=hypot(*net)/length if length else None,
                steps_against_net=sum(x*net[0]+y*net[1] < 0. for x, y in steps),
                median_link_error_px=median(hypot(*v) for v in differences) if differences else None,
                median_axis_errors_px=[median(abs(d[k]) for d in differences)
                                       for k in (0, 1)] if differences else None)


def _phase_closure(chain, independent, shape):
    """A separate phase-only cross-check. Direct-to-first may lose overlap."""
    if chain is None or independent is None or len(chain) < 3:
        return None
    errors = []
    for i in range(1, len(chain)-1):
        pair = i, i+1
        residual = _minus(_delta(chain, pair), _delta(independent, pair))
        errors.append([v-width*round(v/width) for v, width in zip(residual, shape[::-1])])
    return dict(count=len(errors), closure_xy_px=errors,
                within_tolerance=sum(max(map(abs, e)) <= PATH_TOLERANCE_PX for e in errors),
                median_euclidean_px=median(hypot(*e) for e in errors))


def corroborate(predictions, shape=(256, 256), field_um=(2., 2.)):
    """Return a target-free consistency report for one frozen series.

    Only a candidate with a complete, observed triangle network and an
    original issue flag can pass. No diagnostic can reverse an existing refusal.
    """
    paths = predictions["paths"]
    line = paths.get("line_time", paths.get("candidate", {}))
    n = len(line.get("origins_um", ()))
    if n < 3:
        return dict(global_support=False, reason="no_line_time_path")
    pixel = field_um[0]/shape[1], field_um[1]/shape[0]
    audit = line["diagnostics"]
    links = {(e["i"], e["j"]): e for e in audit["link_audit"] if e["used"]}
    loops, checks = _triangles(n, links)
    subset = {key: links[key] for t in loops for key in t}
    points = {k: _points(path, n, pixel) for k, path in paths.items()}
    methods = {k: _audit_path(p, paths[k].get("accepted", False), links, loops)
               for k, p in points.items()}
    bounds = _bounds(n, links, shape, pixel)
    strict = _bounds(n, subset, shape, pixel)
    velocity = audit.get("line_velocity_px_per_scan")
    shear = _bounds(n, links, shape, pixel, velocity) if velocity else None
    if not strict["feasible"]:
        for result in methods.values():
            result.update(global_support=False, status="incompatible_triangle_network")
    return dict(frames=n, prefit_links=len(links), eligible_triplets=len(loops),
                eligible_links=len(subset), complete_triplets=checks,
                components=_labels(_groups(n, links)),
                corroborated_components=_labels(_groups(n, subset)),
                methods=methods, global_support=any(v["global_support"] for v in methods.values()),
                phase_only_closure=_phase_closure(points.get("leveled_phase"),
                                                  points.get("to_first"), shape),
                assumed_link_error_px=CONDITIONAL_LINK_ERROR_PX,
                all_link_bounds=bounds, triangle_link_bounds=strict, shear_bounds=shear)
