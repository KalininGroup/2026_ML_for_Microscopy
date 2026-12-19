"""Verify released receipts, arithmetic and local connectivity. No fits or raw visits."""
from pathlib import Path
from hashlib import sha256
from math import dist, isclose, sqrt
import json
import csv
import os

for key in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE
STUDY = BASE / 'evidence'
INCIDENT = '40c5173225e2ebbfb93d6b7c9d333497a7dbe3a7a61fa2dd917a34cfd6fa07a4'
COMPLETE = '573037605d5247e9ed1860ec778245e05705017d94541bcd06a7e4a9f4ef7389'
PRIOR = 'a5ff2ade5be43091091fb87e4b3a554add073ae490d4319f3a3fdc7bedd6d2de'
PITCH = 10/256
MODES = ('full', 'even', 'odd')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()



# Exact exceptions for local execution records and administrative text.
_DISTRIBUTION = {
  "evidence/budget.json": [
    "99f0cffb21f8fe06c6e2fdd35feb2a7d5a1d24c78d5983a24e83d331262a8685",
    None
  ],
  "evidence/grant.json": [
    "c2e32bba55a6eb1f2858019a16b9ab807b9369d72fda43f4be39538846070d14",
    None
  ],
  "evidence/progress.log": [
    "c31e1cfb364d09bb606951e89b1cd2030655668fe9cb474291bc390a455fcce3",
    None
  ]
}

def exported_record(path, expected):
    from hashlib import sha256
    base = Path(__file__).resolve().parents[0]
    key = path.resolve().relative_to(base).as_posix()
    if key not in _DISTRIBUTION:
        return False
    original, published = _DISTRIBUTION[key]
    if original != expected:
        raise ValueError("Unexpected historical digest for " + key)
    if published is None:
        if path.exists() or path.is_symlink():
            raise ValueError("Unexpected administrative file " + key)
    elif sha256(path.read_bytes()).hexdigest() != published:
        raise ValueError("Changed public text " + key)
    return True

def verify():
    partial = BASE / 'partial.sha256'
    assert digest(partial) == INCIDENT and digest(STUDY / 'complete.sha256') == COMPLETE
    for path, directory in [
                            *((STUDY/name, STUDY) for name in
                              ['complete.sha256', 'trial.sha256', 'before.sha256'])]:
        for row in path.read_text().splitlines():
            expected, name = row.split('  ', 1)
            if not exported_record(directory/name,expected):
                assert digest(directory/name) == expected, name
    assert digest(STUDY/'LSFO-predictions.json') == PRIOR
    assert PRIOR+'  study/LSFO-predictions.json' in partial.read_text().splitlines()
    design = (STUDY/'design.sha256').read_text().splitlines()
    for name in ('held13.md', 'CONT13.md'):
        assert digest(BASE/'methods'/name) + '  ' + name in design


def groups(n, covered):
    # Components from direct consecutive edges in all accepted three-cycles.
    blocks = []
    for i in range(1, n):
        if i in covered:
            if not blocks or blocks[-1][-1] != i:
                blocks.append([i])
            blocks[-1].append(i + 1)
    return blocks


def area(rectangles):
    """Union by elementary cells on the Cartesian product of edge coordinates."""
    xy = np.asarray([b for b in rectangles if np.all(b[1] > b[0])])
    if not len(xy):
        return 0.
    x, y = (np.unique(xy[:, :, k]) for k in (0,1))
    occupied = np.zeros((x.size-1, y.size-1),dtype=bool)
    for lo, hi in xy:
        i, j = np.searchsorted(x,[lo[0],hi[0]])
        k, l = np.searchsorted(y,[lo[1],hi[1]])
        occupied[i:j,k:l] = True
    return float(np.sum(np.outer(np.diff(x),np.diff(y))*occupied))


def check_conditional_area(links, reported, velocities=None):
    """Independent interval propagation from the frozen signed links only."""
    n = 30
    bound = np.full((n,n,2),np.inf)
    for i in range(n):
        bound[i,i] = 0
    for (i,j),edge in links.items():
        v = np.asarray(edge['full']['shift_px'])
        bound[i,j],bound[j,i] = v+3, -v+3
    # Repeated min-plus squaring covers all simple paths of up to 29 edges.
    for _ in range(5):
        bound = np.min(bound[:,:,None,:]+bound[None,:,:,:],axis=1)
    if np.min(bound[np.arange(n),np.arange(n)]) < -1e-7:
        assert not reported['feasible']
        return
    assert reported['feasible']
    half = np.zeros((n,2)) if velocities is None else np.abs(np.array(velocities))/2
    unseen = set(range(n))
    bounds = []
    while unseen:
        nodes = np.flatnonzero(np.isfinite(bound[min(unseen),:,0]))
        unseen -= set(nodes)
        lo_areas,hi_areas = [],[]
        for i in nodes:
            lo = -bound[nodes,i,:] - half[nodes]
            hi = bound[i,nodes,:] + half[nodes]
            lo_areas.append(area(zip(hi,lo+256))/128**2)
            hi_areas.append(area(zip(lo,hi+256))/128**2)
        bounds.append((max(lo_areas),min(hi_areas)))
    assert isclose(max(b[0] for b in bounds),reported['lower_um2'])
    assert isclose(sum(b[1] for b in bounds),reported['upper_um2'])


def verify_local(pred):
    ts = pred['triangles']
    assert len(set(pred['checksums'])) == ts['frames'] == 30
    line = pred['paths']['line_time']['diagnostics']
    direct = {(x['i'], x['j']): x for x in line['link_audit'] if x['used']}
    eligible, complete = [], {}
    for i in range(28):
        ends = [(i,i+1), (i+1,i+2), (i,i+2)]
        if not all(k in direct for k in ends):
            continue
        closure = []
        for mode in MODES:
            x, y, z = [direct[k][mode]['shift_px'] for k in ends]
            closure.append(dist([a+b for a,b in zip(x,y)],z))
        complete[i+1] = closure
        curv = min(direct[k][m]['curvature_ratio'] for k in ends for m in MODES)
        if curv >= 1/9 and max(closure) <= 3:
            eligible.append(ends)
    assert len(eligible) == ts['eligible_triplets']
    assert ts['assumed_link_error_px'] == 3
    subset = {k:direct[k] for ends in eligible for k in ends}
    assert len(subset) == ts['eligible_links'] and len(direct) == ts['prefit_links']
    check_conditional_area(direct,ts['all_link_bounds'])
    check_conditional_area(direct,ts['shear_bounds'],line['line_velocity_px_per_scan'])
    check_conditional_area(subset,ts['triangle_link_bounds'])
    assert set(complete) == {t['first'] for t in ts['complete_triplets']}
    for t in ts['complete_triplets']:
        for m, value in zip(MODES, complete[t['first']]):
            assert isclose(value, t['closure_px'][m], abs_tol=1e-6)
    results = {}
    for name,path in pred['paths'].items():
        origins = path['origins_um']
        assert len(origins) == 30
        ori = np.asarray(origins)
        assert isclose(area(zip(ori,ori+2)),path['area_um2'])
        edges = set()
        n = 0
        for ends in eligible:
            worst = max(abs((origins[j][k]-origins[i][k])*128 -
                            direct[i,j][m]['shift_px'][k])
                        for i,j in ends for m in MODES for k in (0,1))
            if worst <= 4:
                n += 1
                edges.update(i+1 for i,j in ends if j-i == 1)
        blocks = groups(30, edges)
        prior = ts['methods'][name]
        assert prior['supported_frames'] == blocks
        assert prior['triplets_supported'] == n
        assert not prior['global_support'] and len(edges) < 29
        results[name] = {'triplets': n, 'blocks': [[b[0],b[-1]] for b in blocks],
                         'supported_links': sorted(edges)}
    assert not ts['global_support']
    return results, complete


def visible_checks(overview, mask):
    assert mask.shape == (256,256) and mask.dtype == np.bool_
    ref = overview['primary']
    assert sha256(mask.tobytes()).hexdigest() == ref['visible_mask_sha256']
    assert ref['visible_area_um2'] == mask.sum()*PITCH**2
    assert [mask[-1].sum(), mask[0].sum(), mask[:,0].sum(), mask[:,-1].sum()] == [
        ref['diagnostics']['touching_pixels'][k] for k in ('top','bottom','left','right')]
    # Check both reported areas against the same frozen binary map. No segmentation.
    padded = np.pad(mask, 1)
    cross, box = mask.copy(), mask.copy()
    for row in range(3):
        for col in range(3):
            neighbour = padded[row:row+256,col:col+256]
            box &= neighbour
            if row == 1 or col == 1:
                cross &= neighbour
    assert cross.sum()*PITCH**2 == ref['diagnostics']['eroded_visible_area_um2']
    A = float(box.sum()*PITCH**2)
    assert A == overview['sensitivity']['eroded_um2']
    width = 2 + 0.2 + sqrt(2)*PITCH
    span = max(0.,sqrt(A/2)-width)
    assert isclose(span,overview['sensitivity']['half_contact_lower_um'])
    assert isclose(width**2/A,overview['sensitivity']['fixed_fraction_ceiling'])
    return {'tested_area_um2': A, 'conditional_span_um': span,
            'conditional_fraction_ceiling': min(1.,width**2/A)}


def read_reports():
    verify()
    records = {}
    with np.load(STUDY/'surfaces.npz', allow_pickle=False) as z:
        for mat in ('LSFO','LSMO'):
            pred = json.loads((STUDY/f'{mat}-predictions.json').read_text())
            over = json.loads((STUDY/f'{mat}-overview.json').read_text())
            assert set(pred['angles']) == {over['angle']} and over['overview_field'] == [10.,10.]
            result, loops = verify_local(pred)
            mask = z[mat+'_visible']
            checked = visible_checks(over,mask)
            ref = over['published_area_um2']
            with (STUDY/f'{mat}-scores.csv').open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == len(result) == 10
            for r in rows:
                p = pred['paths'][r['method']]
                assert isclose(float(r['area_um2']),p['area_um2'])
                assert isclose(float(r['absolute_difference_um2']),abs(ref-p['area_um2']))
                assert (r['supported'] == 'True') == p['accepted']
            best = min(rows,key=lambda r:float(r['absolute_difference_um2']))['method']
            records[mat] = {'mask':mask, 'height':z[mat+'_height'], 'local':result,
                            'closest':best, 'bounds':checked, 'published':ref,
                            'visible':over['primary']['visible_area_um2'],
                            'closest_area':pred['paths'][best]['area_um2'],
                            'line_area':pred['paths']['line_time']['area_um2'],
                            'failed_loop_px':loops[16][0] if mat=='LSMO' else None}
    return records


if __name__ == '__main__':
    result = read_reports()
    print(json.dumps({m:{k:v for k,v in r.items() if k not in ('mask','height')}
                     for m,r in result.items()},indent=2))
