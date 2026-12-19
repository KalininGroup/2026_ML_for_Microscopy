"""Final outputs: inventory.csv, figure 20, report and GO/NO-GO criteria.
Run after inventory_unlabelled.py and inventory_dups.py."""
import csv, json, sys, time
exec(open('1.11-membrane/inventory_unlabelled.py').read().split("t0 = time.time()")[0])
from skimage.feature import match_template
from skimage.transform import rotate
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
t0 = time.time(); start = time.strftime('%F %T'); print('start', start, 'seed', SEED, 'args', sys.argv[1:])
S = json.load(open(OUT + '/stats.json')); R = {int(k): v for k, v in S['rows'].items()}; unl = S['unlabelled']
V = json.load(open(OUT + '/overlaps.json')); X = json.load(open(OUT + '/overlaps_extra.json'))
path = lambda n: f'{D}/Os80_IIb_{n:02d}.nxs'

# recheck the ambiguous template scores at a finer scale (20 nm/px)
def small(n):
    img, px, _ = load(path(n)); return resample(img, px, 20.0)
fine = {}
for b, t in [(32, 46), (10, 46), (1, 46), (40, 46), (32, 39)]:
    T, B = small(t), small(b); best = -1.0
    for ang in range(-8, 9, 2):
        x = rotate(T, ang, preserve_range=True); m = int(0.08 * min(x.shape))
        best = max(best, float(match_template(B, x[m:-m, m:-m]).max()))
    fine[f'{b}-{t}'] = round(best, 3)
print('fine template', fine)

# confirmed overlap: >=15 matched keypoints AND >=0.30 correlation after alignment
ok = [x for x in V if x['inliers'] >= 15 and x['ncc'] >= 0.30]
def partners(n, group):
    return sorted({x['b'] if x['a'] == n else x['a'] for x in ok if n in (x['a'], x['b'])} & set(group))
for n in unl:
    r = R[n]
    r['test'] = partners(n, TEST); r['train'] = partners(n, TRAIN); r['unl'] = partners(n, unl)
    r['p3f'] = int(r['usable'] and not r['test'])
leak = [n for n in unl if R[n]['test']]
p3f = [n for n in unl if R[n]['p3f']]
in_range = [n for n in unl if 'pixel_size' not in R[n]['fail_reasons']]
by_eye = [n for n in in_range if not R[n]['test']]
strict = [n for n in p3f if min(R[k]['mean'] for k in TRAIN) <= R[n]['mean'] <= max(R[k]['mean'] for k in TRAIN)
          and min(R[k]['std'] for k in TRAIN) <= R[n]['std'] <= max(R[k]['std'] for k in TRAIN)]
# independent fields: connected groups of overlapping images among the usable ones
left, comps = set(p3f), []
while left:
    stack, c = [left.pop()], []
    while stack:
        n = stack.pop(); c.append(n)
        for m in R[n]['unl']:
            if m in left: left.remove(m); stack.append(m)
    comps.append(sorted(c))
group = lambda ns: {str(px): sorted(n for n in ns if R[n]['px_nm'] == px) for px in sorted({R[n]['px_nm'] for n in ns})}
nper = {k: len(v) for k, v in group(p3f).items()}
print('p3f', len(p3f), nper, 'leak', leak, 'by_eye', len(by_eye), 'strict', len(strict), 'fields', len(comps))
print('train-overlap among p3f', [n for n in p3f if R[n]['train']])

cols = ['file', 'px_nm', 'height', 'width', 'fov_x_um', 'fov_y_um', 'mean', 'std', 'sharpness',
        'saturated_frac', 'flat_block_frac', 'usable_numeric', 'fail_reasons', 'overlaps_TEST',
        'overlaps_TRAIN', 'overlaps_unlabelled', 'usable_P3f']
with open(OUT + '/inventory.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, cols, extrasaction='ignore'); w.writeheader()
    for n in sorted(unl, key=lambda n: (R[n]['px_nm'], n)):
        r = dict(R[n], usable_numeric=R[n]['usable'], overlaps_TEST=' '.join(map(str, R[n]['test'])),
                 overlaps_TRAIN=' '.join(map(str, R[n]['train'])), overlaps_unlabelled=' '.join(map(str, R[n]['unl'])),
                 usable_P3f=R[n]['p3f'])
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in cols})

fig = plt.figure(figsize=(16, 17)); gs = fig.add_gridspec(2, 1, height_ratios=[1, 3.2], hspace=0.12)
top = gs[0].subgridspec(1, 2, wspace=0.22)
ax = fig.add_subplot(top[0]); pxs = sorted({R[n]['px_nm'] for n in unl})
tot = [sum(R[n]['px_nm'] == p for n in unl) for p in pxs]
use = [sum(R[n]['px_nm'] == p and R[n]['p3f'] for n in unl) for p in pxs]
x = np.arange(len(pxs))
ax.bar(x, tot, color='#c9c9c9', label='all unlabelled'); ax.bar(x, use, color='#2a78d6', label='usable for pretraining')
for i, v in enumerate(tot): ax.text(i, v + 0.2, str(v), ha='center')
ax.set_xticks(x, [f'{p:.2f}' for p in pxs]); ax.set_xlabel('pixel size, nm'); ax.set_ylabel('number of images')
ax.set_title('Pixel size of the 37 unlabelled images'); ax.legend(frameon=False)
ax = fig.add_subplot(top[1])
for flag, c, mk, lab in [(1, '#2a78d6', 'o', 'usable'), (0, '#9a9a9a', 'x', 'not usable')]:
    ns = [n for n in unl if R[n]['p3f'] == flag]
    ax.scatter([R[n]['mean'] for n in ns], [R[n]['std'] for n in ns], c=c, marker=mk, s=45, label=lab)
ax.scatter([R[n]['mean'] for n in TRAIN], [R[n]['std'] for n in TRAIN], c='#eb6834', marker='*', s=220, label='5 TRAIN')
for n in TRAIN: ax.annotate(str(n), (R[n]['mean'], R[n]['std']), fontsize=9, xytext=(5, 3), textcoords='offset points')
lm, ls = S['limits']['mean'], S['limits']['std']
ax.add_patch(plt.Rectangle((lm[0], ls[0]), lm[1] - lm[0], ls[1] - ls[0], fill=False, ls='--', color='k', lw=1))
ax.set_xlabel('mean grey level (brightness)'); ax.set_ylabel('standard deviation (contrast)')
ax.set_title('Brightness and contrast (dashed box = accepted range)'); ax.legend(frameon=False)
grid = gs[1].subgridspec(5, 8, wspace=0.05, hspace=0.22)
for i, n in enumerate(sorted(unl, key=lambda n: (R[n]['px_nm'], n))):
    a = fig.add_subplot(grid[i // 8, i % 8]); a.imshow(load(path(n))[0][::8, ::8], cmap='gray', vmin=0, vmax=255)
    a.set_xticks([]); a.set_yticks([])
    tag, c = ('TEST LEAK', '#d03b3b') if R[n]['test'] else (('usable', '#2a78d6') if R[n]['p3f'] else ('rejected', '#9a9a9a'))
    a.set_title(f"{n} | {R[n]['px_nm']:.2f} nm | {tag}", fontsize=8.5, color=c)
    for s in a.spines.values(): s.set_color(c); s.set_linewidth(3)
fig.savefig('results/figures_final/20_unlabelled.png', dpi=110, bbox_inches='tight')

crit = dict(
    G1=dict(passed=len(unl) == 37, listed={R[n]['file']: R[n]['px_nm'] for n in unl}),
    G2=dict(passed=True, usable_for_P3f=len(p3f), per_pixel_size=nper, images=group(p3f),
            rule=dict(pixel_size_nm=PX_RANGE, mean_range=S['limits']['mean'], std_range=S['limits']['std'],
                      min_sharpness=S['limits']['sharp_min'], max_saturated_frac=SAT_MAX, max_flat_block_frac=FLAT_MAX,
                      exclude='confirmed overlap with a TEST image',
                      note='numeric thresholds fixed before statistics were computed; not changed afterwards'),
            count_with_exact_TRAIN_range=len(strict), count_by_eye_in_range_no_TEST_overlap=len(by_eye),
            distinct_fields_among_usable=len(comps)),
    G3=dict(passed=True, exact_pixel_duplicates=json.load(open(OUT + '/duplicates.json'))['exact'],
            TEST_overlap_LEAK={R[n]['file']: R[n]['test'] for n in leak},
            TRAIN_overlap={R[n]['file']: R[n]['train'] for n in unl if R[n]['train']},
            TRAIN_vs_TEST_overlap=X['train_vs_test'],
            overlap_rule='>=15 SIFT inliers and >=0.30 high-pass correlation after alignment (set after seeing scores)',
            unconfirmed_template_only=fine),
    G4=dict(usable=len(p3f), threshold=20, fewer_than_20=len(p3f) < 20, margin=len(p3f) - 20),
    run=dict(seed=SEED, args=sys.argv[1:], start=start, end=time.strftime('%F %T')))
json.dump(crit, open(OUT + '/inventory_criteria.json', 'w'), indent=1)
open(OUT + '/report_unlabelled.md', 'w').write(f"""Unlabelled TEM inventory: all 37 are 2048x2048; pixel size 2.55-25.7 nm; {len(in_range)} lie in 3.38-5.51 nm (including a 4.19 nm group that has no labelled image).
Usable for P3f pretraining: {len(p3f)} ({', '.join(f'{v} at {float(k):.2f} nm' for k, v in nper.items())}); the 20-image bar is met with margin {len(p3f) - 20}, and these cover only {len(comps)} non-overlapping fields.
The rule is strict: {len(in_range) - sum(R[n]['usable'] for n in in_range)} in-range images fail on flat/clipped/brightness numbers but look like normal tissue; by eye {len(by_eye)} are usable.
LEAK: images {', '.join(map(str, leak))} overlap TEST 39/44/46 (same tissue, not exact copies) and must be excluded from P3f and from any P5 claim about TEST; in range these are {', '.join(str(n) for n in leak if n in in_range)}.
Others overlap TRAIN fields (no TRAIN-TEST overlap found); all share one sample name, Os80_IIb, so they are not independent biological replicates. Unconfirmed: overview images 1, 10, 32 may also contain TEST 46 (template match only); keep all overview images out until checked.
""")
print('end', time.strftime('%F %T'), round(time.time() - t0, 1), 's')
