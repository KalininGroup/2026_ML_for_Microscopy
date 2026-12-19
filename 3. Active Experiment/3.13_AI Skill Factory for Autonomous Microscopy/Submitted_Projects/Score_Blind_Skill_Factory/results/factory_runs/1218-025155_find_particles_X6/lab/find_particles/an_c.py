"""F1 of the new skill's pipeline on saved frames for all six requests (development only: truth used for grading)."""
import importlib.util
import math
import pickle
import sys
import warnings

import numpy as np
from scipy import ndimage as ndi

warnings.filterwarnings('ignore')
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SK = 'results/factory_runs/1218-025155_find_particles_X6/loop2/find_particles/try1/skill.py'
spec = importlib.util.spec_from_file_location('t1a', SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

REQ = [((lo, 3 * lo), asp) for lo in (10, 20, 40) for asp in ((1.0, 1.6), (3.0, 50.0))]


def frames_of(res, nsum=None):
    fr = [r for r in res['imgs'] if r['n'] == 4096]
    fr = [r for r in fr if abs(r['t'] - fr[-1]['t']) < 1e-6]
    px = fr[0]['px']
    imgs = [r['img'].astype(float) for r in fr]
    if nsum:
        imgs = imgs[:nsum]
    if len(imgs) == 1:
        return imgs[0], px
    big, _ = mod._coadd(imgs)
    return big, px


def f1_for(found, tr, T, size, asp):
    sel = []
    for i, t in enumerate(tr):
        a = t['L'] / t['d'] if t['L'] else 1.0
        if size[0] <= t['deq'] <= size[1] and asp[0] <= a <= asp[1] and abs(T[i, 0]) <= 3000 and abs(T[i, 1]) <= 3000:
            sel.append(i)
    used, tp = set(), 0
    for x, y in found:
        for i in sel:
            if i not in used and math.hypot(T[i, 0] - x, T[i, 1] - y) <= 0.5 * tr[i]['deq'] + 5:
                used.add(i)
                tp += 1
                break
    prec = tp / len(found) if found else 0.0
    rec = tp / len(sel) if sel else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return len(sel), len(found), tp, f1


def run(tag, seed, nsum=None):
    res = pickle.load(open(LAB + '%s_seed%d.pkl' % (tag, seed), 'rb'))
    o = res['out']
    big, px = frames_of(res, nsum)
    th = math.radians(o['axes_angle_deg'])
    e1 = np.array([math.cos(th), math.sin(th)])
    M = np.stack([e1, np.array([-e1[1], e1[0]])], axis=1)
    scale = px / o['pixel_ref_nm']
    cb = (np.array([511.5, 511.5]) + np.array(o['register_shift_ref_px'])) / scale
    Minv = np.linalg.inv(M)
    dets, sig = mod._detect_multi(big, px)
    found = []
    for d in dets:
        if d['border']:
            continue
        w = px * (Minv @ (np.array([d['row'], d['col']]) - cb))
        if abs(w[0]) <= 3000 and abs(w[1]) <= 3000:
            found.append(dict(x=w[0], y=w[1], deq=d['deq'], asp=d['asp'], sm=d['sm']))
    tr = res['truth']
    T = np.array([(t['x'] - res['centre'][0], t['y'] - res['centre'][1]) for t in tr])
    out = []
    for size, asp in REQ:
        elong = asp[0] >= 2.0
        lo_a = 2.0 if elong else 0.0
        hi_a = 1e9 if elong else min(2.0, 1.3 * asp[1])
        fnd = [(f['x'], f['y']) for f in found
               if f['deq'] + 0.75 * f['sm'] * px >= size[0] and f['deq'] - 0.75 * f['sm'] * px <= size[1] and lo_a <= f['asp'] <= hi_a]
        n, nf, tp, f1 = f1_for(fnd, tr, T, size, asp)
        out.append('%d-%d %s: true %d found %d tp %d F1 %.2f' % (size[0], size[1], 'rod' if elong else 'rnd', n, nf, tp, f1))
    print(tag, seed, 'nsum', nsum, 'sigma %.4f' % sig, 'ndet', len(found))
    for s in out:
        print('   ', s)


if __name__ == '__main__':
    tag, seed = sys.argv[1], int(sys.argv[2])
    ns = [None] + [int(a) for a in sys.argv[3:]]
    for n in ns:
        run(tag, seed, n)
