"""Offline: split the misses of a skill's candidate pool using truth (development only).
usage: l4_split.py <skill.py> <seed>   (needs l4seed<seed>.pkl)"""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[2])
D = pickle.load(open(LAB + 'l4seed%d.pkl' % seed, 'rb')); tr = D['truth']; par = D['params']
tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
x0, y0 = D['x0y0']
res = mod._analyse(tiles, D['px'], 1024, x0, y0, par['size_nm'], par['aspect'], True)
# detections: x, y, eqd, a, de, e_lo, e_hi, a_lo, a_hi, dA, L, W, dark, t, ring, area (stage nm, offset removed by x0*1e9)
det = np.array(res['detections'])
print('seed', seed, par, 'ndet', len(det), 'returned', res['returned_total'], 't', res['edge_doublet_nm'])
want = [p for p in tr if par['size_nm'][0] <= p['d'] <= par['size_nm'][1] and par['aspect'][0] <= p['a'] <= par['aspect'][1]
        and abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000]
print('wanted', len(want))
# note: truth frame: p['x'] already has the offset removed -> same frame as detections (stage readback frame)
rows = []
for p in want:
    dd = np.hypot(det[:, 0] - p['x'], det[:, 1] - p['y'])
    tol = 0.5 * p['d'] + 5
    ok = np.where(dd <= tol)[0]
    if len(ok) == 0:
        j = int(np.argmin(dd)); rows.append((p['d'], p['shape'], False, dd[j], np.nan, np.nan, np.nan, np.nan, np.nan, 0)); continue
    # nearest among those within tol
    j = ok[np.argmin(dd[ok])]
    inwin = (res and det[j, 6] >= par['size_nm'][0] and det[j, 5] <= par['size_nm'][1] and det[j, 8] >= par['aspect'][0] and det[j, 7] <= par['aspect'][1])
    rows.append((p['d'], p['shape'], True, dd[j], det[j, 2], det[j, 3], det[j, 9], det[j, 10], det[j, 11], int(inwin)))
n = len(rows)
nodet = [r for r in rows if not r[2]]
det_ = [r for r in rows if r[2]]
print('no detection within tol: %d (%.2f); detected %d; of detected, passing the cut: %d' % (len(nodet), len(nodet) / n, len(det_), sum(r[9] for r in det_)))
for sh in ('cube', 'sphere', 'rod'):
    rs = [r for r in rows if r[1] == sh]
    if not rs: continue
    nd = [r for r in rs if not r[2]]; dd_ = [r for r in rs if r[2]]
    print(' %-6s n %3d  nodet %3d  detected-pass %3d  detected-cut %3d' % (sh, len(rs), len(nd), sum(r[9] for r in dd_), sum(1 - r[9] for r in dd_)))
bins = [40, 50, 60, 80, 120.01]
for b0, b1 in zip(bins[:-1], bins[1:]):
    rs = [r for r in rows if b0 <= r[0] < b1]
    if not rs: continue
    nd = sum(1 for r in rs if not r[2]); dd_ = [r for r in rs if r[2]]
    ratio = np.array([r[4] / r[0] for r in dd_]) if dd_ else np.array([np.nan])
    asp = np.array([r[5] for r in dd_]) if dd_ else np.array([np.nan])
    dA = np.array([r[6] - 0 for r in dd_]) if dd_ else np.array([np.nan])
    print('  true d [%g,%g): n %3d nodet %3d (%.2f) pass %3d  est/true eqd median %.2f p10 %.2f p90 %.2f  est asp median %.2f  frac asp>1.01 %.2f  dA/d median %.2f' % (
        b0, b1, len(rs), nd, nd / len(rs), sum(r[9] for r in dd_), np.nanmedian(ratio), np.nanpercentile(ratio, 10), np.nanpercentile(ratio, 90),
        np.nanmedian(asp), np.nanmean(asp > 1.01), np.nanmedian(dA / np.array([r[0] for r in dd_])) if dd_ else np.nan))
# nearest-detection distance for the no-det particles
nd_rows = np.array([[r[0], r[3]] for r in nodet])
if len(nd_rows):
    print(' no-det: distance to nearest detection (nm) median %.1f ; fraction within 3*tol %.2f ; true d median %.1f' % (
        np.median(nd_rows[:, 1]), np.mean(nd_rows[:, 1] <= 3 * (0.5 * nd_rows[:, 0] + 5)), np.median(nd_rows[:, 0])))
# false positives: returned detections not matching any wanted particle -> nearest true particle (any)
allx = np.array([[p['x'], p['y'], p['d'], p['a']] for p in tr]); shp = [p['shape'] for p in tr]
ret = [d for d in det if (d[6] >= par['size_nm'][0] and d[5] <= par['size_nm'][1] and d[8] >= par['aspect'][0] and d[7] <= par['aspect'][1]
                          and abs(d[0] + 0) < 1e9)]
fp = []
for d in ret:
    if abs(d[0] - x0 * 1e9) > 3000 or abs(d[1] - y0 * 1e9) > 3000: continue
    dd = np.hypot(allx[:, 0] - d[0], allx[:, 1] - d[1])
    j = int(np.argmin(dd))
    tol = 0.5 * allx[j, 2] + 5
    is_want = par['size_nm'][0] <= allx[j, 2] <= par['size_nm'][1] and par['aspect'][0] <= allx[j, 3] <= par['aspect'][1]
    fp.append((dd[j] <= tol, is_want, shp[j], allx[j, 2], allx[j, 3], d[2], d[3]))
print('returned in box: %d ; near a true particle %d ; of those wanted %d' % (len(fp), sum(f[0] for f in fp), sum(f[0] and f[1] for f in fp)))
nm = [f for f in fp if not f[0]]
print(' returned with no true particle in tol: %d' % len(nm))
unw = [f for f in fp if f[0] and not f[1]]
print(' returned on an UNWANTED true particle: %d; shapes %s ; true d median %.1f ; true a median %.2f ; est eqd median %.1f' % (
    len(unw), {s: sum(1 for f in unw if f[2] == s) for s in ('cube', 'sphere', 'rod')}, np.median([f[3] for f in unw]) if unw else 0,
    np.median([f[4] for f in unw]) if unw else 0, np.median([f[5] for f in unw]) if unw else 0))
