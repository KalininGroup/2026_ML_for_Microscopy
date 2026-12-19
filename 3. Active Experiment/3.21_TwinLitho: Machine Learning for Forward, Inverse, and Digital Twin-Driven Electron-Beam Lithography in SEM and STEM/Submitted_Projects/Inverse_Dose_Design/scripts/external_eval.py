"""Test the solver on the host's v2 engine, its portal, and unseen layouts.

Three commands:

  case   Solve one case and write the two JSON files that the host's
         evaluation portal (challenge.html) scores. The case is any preset,
         family and seed, or your own 80 x 80 mask (PNG or .npy).
           python scripts/external_eval.py case --family bowtie --seed 2026
           python scripts/external_eval.py case --mask my_shape.png --mode STEM --material HSQ/Si

  sweep  Unseen-layout benchmark on v2 physics: all four presets, all four
         families, fresh seeds, plus shapes the host never generates
         (crosses, L-bends, letters, random polygons). Writes
         results/external_sweep.csv.

  blind  Hidden-process test: plan on the nominal settings, then score on
         drift, gain and blur drawn at random and kept from the solver.

Scores are the portal's: inverse IoU (planned dose) and virtual IoU (dose as
the virtual instrument delivers it in whole dwell ticks).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tli import v2  # noqa: E402

tw = v2.tw
N = tw.N


# ---------- targets the host's generator never makes ----------------------

def _grid():
    y, x = np.indices((N, N))
    return (x - 39.5) * tw.PITCH, (y - 39.5) * tw.PITCH


def novel_shape(kind, seed):
    rng = np.random.default_rng(seed)
    x, y = _grid()
    if kind == 'cross':
        w, L = rng.uniform(1.5, 4), rng.uniform(10, 15)
        m = ((np.abs(x) < w / 2) & (np.abs(y) < L)) | ((np.abs(y) < w / 2) & (np.abs(x) < L))
    elif kind == 'lbend':
        w = rng.uniform(1.5, 4)
        m = ((np.abs(x + 5) < w / 2) & (y > -12) & (y < 8)) | ((np.abs(y - 8) < w / 2) & (x > -5 - w / 2) & (x < 12))
        m |= (np.abs(x - 6) < w / 2) & (np.abs(y + 6) < 1.5 * w)   # a short isolated stub nearby
    elif kind == 'letters':
        m = _text_mask(rng.choice(['MIC', 'TLX', 'AFM', 'STM', 'EBL']))
    elif kind == 'polygon':
        m = np.zeros((N, N), bool)
        for _ in range(rng.integers(2, 5)):
            cx, cy = rng.uniform(-10, 10, 2)
            k = rng.integers(3, 7)
            ang = np.sort(rng.uniform(0, 2 * np.pi, k))
            rad = rng.uniform(3, 7, k)
            m |= _poly(x, y, cx + rad * np.cos(ang), cy + rad * np.sin(ang))
    else:
        raise ValueError(kind)
    return m.astype(float)


def _poly(x, y, px, py):
    inside = np.zeros(x.shape, bool)
    j = len(px) - 1
    for i in range(len(px)):
        c = ((py[i] > y) != (py[j] > y)) & (x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i] + 1e-12) + px[i])
        inside ^= c
        j = i
    return inside


def _text_mask(text):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new('L', (N * 4, N * 4), 0)
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', 110)
    except OSError:
        font = ImageFont.load_default()
    d = ImageDraw.Draw(img)
    bb = d.textbbox((0, 0), text, font=font)
    d.text(((N * 4 - bb[2] - bb[0]) / 2, (N * 4 - bb[3] - bb[1]) / 2), text, fill=255, font=font)
    return np.asarray(img.resize((N, N), Image.BILINEAR)) > 127


def load_mask(path):
    p = Path(path)
    if p.suffix == '.npy':
        a = np.load(p)
    else:
        from PIL import Image
        a = np.asarray(Image.open(p).convert('L').resize((N, N), Image.NEAREST)) > 127
    a = np.asarray(a, float)
    if a.shape != (N, N):
        raise SystemExit('mask must be 80 x 80 (or an image, which is resized)')
    return (a > 0.5).astype(float)


# ---------- scoring --------------------------------------------------------

def score_all(s, t, inst):
    """IoUs and runtime for uniform, the host's v2 inverse and ours."""
    sim = v2.V2Sim(s)
    out = {}
    m = tw.Model(s)
    for name, fn in (('Uniform', lambda: m.uniform(t)),
                     ('Host v2 inverse', lambda: m.inverse(t)),
                     ('Margin (ours)', lambda: v2.solve(s, t, inst)[0])):
        t0 = time.perf_counter()
        d = fn()
        ms = 1e3 * (time.perf_counter() - t0)
        p = v2.iou(v2.develop(sim, d), t)
        v = v2.iou(v2.develop(sim, v2.deliver(d, s, inst)), t)
        out[name] = (p, v, ms)
    return out


def cmd_case(a):
    inst = tw.Instrument(current=a.current)
    kw = dict(family=a.family, seed=a.seed)
    s = tw.Settings.preset(a.mode, a.material, **kw)
    t = load_mask(a.mask) if a.mask else tw.layout(a.family, a.seed)
    if a.planner == 'fast':
        from tli.path import fast_plan
        dose, _ = fast_plan(s, t, inst)
    else:
        dose, _ = v2.solve(s, t, inst)
    inv, drive = v2.portal_files(s, t, dose, inst)
    r = v2.evaluate_pair(inv, drive)
    out = Path(a.out)
    tag = ('fast_' if a.planner == 'fast' else '') + (Path(a.mask).stem if a.mask else f'{a.family}{a.seed}') + f'_{a.mode}_{a.material.replace("/", "-")}_{a.current:g}pA'
    v2.save(out / f'{tag}_inverse.json', inv)
    v2.save(out / f'{tag}_digital_twin.json', drive)
    host = tw.Model(s).inverse(t)
    hp = v2.iou(v2.develop(v2.V2Sim(s), host), t)
    hv = v2.iou(v2.develop(v2.V2Sim(s), v2.deliver(host, s, inst)), t)
    print(f'case {tag}')
    print(f'  ours : inverse IoU {r["inverse_iou"]:.3f}  virtual IoU {r["virtual_iou"]:.3f}  mean {r["mean_iou"]:.3f}'
          f'  shots {len(drive["recipe"]["commands"])}  est. write time {drive["recipe"]["estimated_us"]:.1f} us')
    print(f'  host : inverse IoU {hp:.3f}  virtual IoU {hv:.3f}  mean {(hp + hv) / 2:.3f}')
    print(f'  wrote {out / (tag + "_inverse.json")} and {out / (tag + "_digital_twin.json")}')


def cmd_sweep(a):
    inst = tw.Instrument()
    rows = []
    presets = [('SEM', 'PMMA/Si'), ('SEM', 'HSQ/Si'), ('STEM', 'PMMA/Si'), ('STEM', 'HSQ/Si')]
    seeds = range(a.seed0, a.seed0 + a.n)
    for mode, mat in presets:
        for fam in ('lines', 'dots', 'rings', 'bowtie', 'cross', 'lbend', 'letters', 'polygon'):
            for sd in seeds:
                host_family = fam in ('lines', 'dots', 'rings', 'bowtie')
                s = tw.Settings.preset(mode, mat, family=fam if host_family else 'bowtie', seed=sd)
                t = tw.layout(fam, sd) if host_family else novel_shape(fam, sd)
                if t.sum() == 0:
                    continue
                for meth, (p, v, ms) in score_all(s, t, inst).items():
                    rows.append(dict(preset=f'{mode} {mat}', family=fam, seed=sd, method=meth,
                                     inverse_iou=round(p, 4), virtual_iou=round(v, 4), ms=round(ms, 1)))
        print('done', mode, mat, flush=True)
    path = ROOT / 'results' / 'external_sweep.csv'
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _summary(rows)


def _summary(rows):
    import collections
    g = collections.defaultdict(list)
    for r in rows:
        kind = 'host families' if r['family'] in ('lines', 'dots', 'rings', 'bowtie') else 'novel shapes'
        g[(r['preset'], kind, r['method'])].append(r['virtual_iou'])
        g[('all', kind, r['method'])].append(r['virtual_iou'])
    for k in sorted(g):
        print(f'{k[0]:14s} {k[1]:14s} {k[2]:16s} mean virtual IoU {np.mean(g[k]):.3f}  min {np.min(g[k]):.3f}  n={len(g[k])}')


def cmd_blind(a):
    rng = np.random.default_rng(a.seed0)
    inst = tw.Instrument()
    rows = []
    for i in range(a.n):
        fam = ['lines', 'dots', 'rings', 'bowtie'][i % 4]
        nominal = tw.Settings.preset('SEM', 'PMMA/Si', family=fam, seed=a.seed0 + i)
        hidden = tw.Settings.preset('SEM', 'PMMA/Si', family=fam, seed=a.seed0 + i,
                                    dx=int(rng.integers(-2, 7)), dy=int(rng.integers(-3, 2)),
                                    gain=float(rng.uniform(.8, 1.15)), core=float(rng.uniform(.9, 1.6)))
        t = tw.layout(fam, a.seed0 + i)
        d_nom, _ = v2.solve(nominal, t, inst)
        d_true, _ = v2.solve(hidden, t, inst)
        sim = v2.V2Sim(hidden)
        rows.append((v2.iou(v2.develop(sim, d_nom), t), v2.iou(v2.develop(sim, d_true), t)))
    r = np.array(rows)
    print(f'blind process: plan on nominal settings {r[:, 0].mean():.3f}; plan on the true settings {r[:, 1].mean():.3f} (n={len(r)})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('case')
    c.add_argument('--mode', default='SEM', choices=['SEM', 'STEM'])
    c.add_argument('--material', default='PMMA/Si', choices=['PMMA/Si', 'HSQ/Si'])
    c.add_argument('--family', default='bowtie', choices=['lines', 'dots', 'rings', 'bowtie'])
    c.add_argument('--seed', type=int, default=2026)
    c.add_argument('--mask', help='your own target: an image (resized to 80 x 80, white = expose) or an 80 x 80 .npy')
    c.add_argument('--current', type=float, default=10.0, help='beam current in pA (the portal default is 10)')
    c.add_argument('--out', default=str(ROOT / 'submissions'))
    c.add_argument('--planner', default='nominal', choices=['nominal', 'fast'],
                   help='fast: fewest shots at the same IoU (tli/path.py)')
    s = sub.add_parser('sweep')
    s.add_argument('--seed0', type=int, default=7000)
    s.add_argument('--n', type=int, default=3)
    b = sub.add_parser('blind')
    b.add_argument('--seed0', type=int, default=9000)
    b.add_argument('--n', type=int, default=40)
    a = ap.parse_args()
    dict(case=cmd_case, sweep=cmd_sweep, blind=cmd_blind)[a.cmd](a)


if __name__ == '__main__':
    main()
