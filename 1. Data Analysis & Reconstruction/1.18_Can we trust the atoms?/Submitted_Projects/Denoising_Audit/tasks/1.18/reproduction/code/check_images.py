import numpy as np
from scipy.spatial import cKDTree
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.baseline import predict
from warning import candidates, ranking, pair_views
from pathlib import Path
import sys
from collections import Counter

def assignment(points, refs):
    pairs = pair_views(points, refs)
    assigned = np.full(len(refs), -1, int)
    assigned[pairs[:, 1]] = pairs[:, 0]
    return assigned

def adjacent(a, b, radius):
    return np.array([(i, j) for i, js in enumerate(cKDTree(a).query_ball_tree(cKDTree(b), radius))
                     for j in js], dtype=int).reshape(-1, 2)

def label_map(n, ref_to_pred):
    ids = np.full(n, -1, int)
    matched = np.flatnonzero(ref_to_pred >= 0)
    ids[ref_to_pred[matched]] = matched
    return ids

def metrics_layout(c, g, ref, raw_ref, g_ref, nraw):
    gi, ri = c["gaussian_id"], c["raw_id"]
    raw_labels = label_map(nraw, raw_ref)
    g_labels = label_map(len(g), g_ref)
    extra = g_labels < 0
    missed = g_ref < 0
    lost = missed & (raw_ref >= 0)
    is_extra = np.r_[extra, np.zeros(len(gi)-len(g), bool)]
    paired_raw_extra = np.zeros(len(gi), bool)
    paired_raw_extra[ri >= 0] = raw_labels[ri[ri >= 0]] < 0
    introduced = is_extra & ~paired_raw_extra
    # Endpoints: Gaussian predictions followed by reference coordinates.
    endpoints = np.vstack((g, ref))
    edges = adjacent(c["xy"], endpoints, 2.)
    masks = dict(extra=np.flatnonzero(extra), new_extra=np.flatnonzero(introduced),
                 gaussian_only_extra=np.flatnonzero(is_extra & (ri < 0)),
                 genuine=np.flatnonzero(~extra), new_miss=len(g)+np.flatnonzero(lost))
    # Secondary relocation audit, including ambiguous competitors and residual ties.
    eg, mr = np.flatnonzero(extra), np.flatnonzero(missed)
    links = adjacent(g[eg], ref[mr], 4.)
    e, r = eg[links[:, 0]], mr[links[:, 1]]
    dist = np.linalg.norm(g[e]-ref[r], axis=1)
    used_g, used_r, ambiguous = set(), set(), []
    for k in np.lexsort((r, e, dist)):
        i, j = int(e[k]), int(r[k])
        chosen = i not in used_g and j not in used_r
        if chosen:
            used_g.add(i)
            used_r.add(j)
        ambiguous.append(dict(gaussian_id=i, reference_id=j, distance_px=dist[k],
                              new_miss=int(lost[j]), new_extra=int(introduced[i]), paired=int(chosen)))
    masks["relocation_extra"] = np.array(sorted(used_g), int)
    masks["relocation_new_miss"] = len(g)+np.array(sorted(r for r in used_r if lost[r]), int)
    return edges, masks, ambiguous, raw_labels, g_labels, introduced

def first_rank(order, edges, n, total):
    ranks = np.full(n, n+1)
    ranks[order] = np.arange(1, len(order)+1)
    first = np.full(total, n+1)
    np.minimum.at(first, edges[:, 1], ranks[edges[:, 0]])
    return ranks, first

def measure(folder, row):
    image, ref = read_sample(folder, row)
    raw = predict(image, 0, 4, .25)['xy']
    g = predict(image, 1, 4, .25)['xy']
    raw_ref, g_ref = assignment(raw, ref), assignment(g, ref)
    c = candidates(image, raw, g)
    b = int((c["eligible"] & c["legacy"]).sum())
    edges, masks, ambiguous, raw_labels, g_labels, introduced = metrics_layout(
        c, g, ref, raw_ref, g_ref, len(raw))
    gi = c['gaussian_id']
    result = Counter()
    for method in ('frozen','combined'):
        _, order = ranking(c, method, .9)
        _, first = first_rank(order,edges,len(gi),len(g)+len(ref))
        result[method+'_alerts'] = min(len(order),b)
        for key in ('extra','new_miss'):
            result[method+'_'+key] = int((first[masks[key]]<=b).sum())
    return result

if __name__=='__main__':
    folder = Path(sys.argv[1])
    records = list(read_manifest(folder, 'test'))
    if len(records) != 10:
        raise ValueError('Expected ten experimental images')
    result = sum((measure(folder,r) for r in records), Counter())
    print(dict(result))
    if result != Counter(frozen_alerts=42,combined_alerts=42,frozen_extra=1,combined_extra=5,
                         frozen_new_miss=28,combined_new_miss=19):
        raise SystemExit('Mismatch with archived results')
