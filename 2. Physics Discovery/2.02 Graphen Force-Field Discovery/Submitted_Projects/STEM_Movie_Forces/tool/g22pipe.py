"""From STEM images of doped graphene to a one-page physics check, in one call.

    python g22pipe.py STACK [--nm-per-px X] [--out DIR] [--frames N]

STACK: .npy (frames, H, W[, 1]), .tif/.tiff stack, or a folder of .png/.tif/.npy frames.
Steps: lattice period -> atoms + dopants per frame (atomfind.py) -> Si-C bond ratio for 3-fold lattice dopants
(measure.py) -> comparison with force-field predictions (theory_si.json) -> dopant motion between frames.
Writes DIR/report.json and DIR/report.png.
"""
import argparse, glob, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atomfind import find_atoms, lattice_cc_px
from measure import si_c_ratio

HERE = os.path.dirname(os.path.abspath(__file__))


def load_stack(path, max_frames=None):
    if os.path.isdir(path):
        fs = sorted(f for f in glob.glob(os.path.join(path, '*')) if f.lower().endswith(('.png', '.tif', '.tiff', '.npy')))
        fr = [load_stack(f)[0] for f in fs[:max_frames]]
        return np.array(fr, float)
    if path.endswith('.npy'):
        s = np.load(path, allow_pickle=True)
    elif path.lower().endswith(('.tif', '.tiff')):
        import tifffile; s = tifffile.imread(path)
    else:
        from PIL import Image; s = np.array(Image.open(path).convert('F'))
    s = np.asarray(s, float).squeeze()
    if s.ndim == 2: s = s[None]
    if s.ndim == 4: s = s[..., 0]
    s = s[s.reshape(len(s), -1).std(1) > 0]                     # drop blank frames
    return s[:max_frames]


def track(frames, a):
    """Dopant moves between consecutive frames, in C-C bond lengths (global drift removed)."""
    moves = []
    for A, B in zip(frames[:-1], frames[1:]):
        if A is None or B is None: continue
        sa, sb = A[A[:, 2] == 1, :2], B[B[:, 2] == 1, :2]
        if not len(sa) or not len(sb): continue
        d, j = cKDTree(B[:, :2]).query(A[:, :2]); m = d < 0.3 * a
        sh = np.median(B[j[m], :2] - A[m, :2], 0) if m.sum() > 20 else np.zeros(2)
        dd, _ = cKDTree(sb).query(sa + sh); moves += list(dd / a)
    return np.array(moves)


def analyze(stack, nm_per_px=None, theory=None):
    a = float(np.median([lattice_cc_px(f) for f in stack[:: max(1, len(stack) // 10)]]))
    frames, info = [], []
    for f in stack:
        p, i = find_atoms(f, a_cc=a); frames.append(p); info.append(i)
    ratio = si_c_ratio(frames, a)
    mv = track(frames, a)
    th = theory or json.load(open(os.path.join(HERE, 'theory_si.json')))
    rep = dict(n_frames=len(stack), image_px=list(stack.shape[1:]), a_cc_px=round(a, 3),
               nm_per_px_from_lattice=round(0.142 / a, 5), nm_per_px_given=nm_per_px,
               atoms_per_frame=float(np.mean([i['n_atoms'] for i in info])), dopants_per_frame=float(np.mean([i['n_dopants'] for i in info])),
               si_c_ratio=ratio, dopant_moves=dict(n=int(len(mv)), median_cc=float(np.median(mv)) if len(mv) else None,
                                                   jump_fraction=float(np.mean((mv > 0.6) & (mv < 1.4))) if len(mv) else None))
    if ratio.get('n_bonds'):
        z = {k: (v - ratio['median']) / ratio['sem'] for k, v in th['projected_SiC_over_CC'].items()}
        rep['theory_vs_data_sigma'] = {k: round(v, 1) for k, v in z.items()}
        rep['verdict'] = {k: ('consistent' if abs(v) < 2 else 'off') for k, v in z.items()}
    return rep, frames


def figure(stack, frames, rep, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from scipy import ndimage as ndi
    plt.rcParams.update({'font.family': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 18})
    th = json.load(open(os.path.join(HERE, 'theory_si.json')))['projected_SiC_over_CC']
    fig, ax = plt.subplots(1, 3, figsize=(24, 7.5), gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
    k = 0; F = frames[k]
    ax[0].imshow(ndi.gaussian_filter(stack[k], 1), cmap='gray'); ax[0].plot(F[F[:, 2] == 0, 1], F[F[:, 2] == 0, 0], '.', color='tab:cyan', ms=2)
    ax[0].plot(F[F[:, 2] == 1, 1], F[F[:, 2] == 1, 0], 'o', mfc='none', mec='tab:red', ms=12, mew=2.5); ax[0].axis('off')
    ax[0].set_title(f'a  Frame {k}: {int((F[:, 2] == 0).sum())} C, {int(F[:, 2].sum())} dopants found')
    r = rep['si_c_ratio']; names = list(th); vals = [th[n] for n in names]
    if r.get('n_bonds'):
        ax[1].axvspan(r['median'] - 2 * r['sem'], r['median'] + 2 * r['sem'], color='tab:red', alpha=0.15, label='data ± 2 SE')
        ax[1].axvline(r['median'], color='tab:red', lw=3, label=f"data {r['median']:.3f} ({r['n_sites']} sites)")
    ax[1].scatter(vals, range(len(names)), s=260, c=['tab:blue', 'tab:orange', 'tab:green', '0.35', '0.65'][:len(names)], edgecolor='k', zorder=3)
    ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels(names); ax[1].set_xlim(1.06, 1.17); ax[1].set_ylim(-0.6, len(names) + 0.9)
    ax[1].legend(loc='upper right', fontsize=15, frameon=False)
    ax[1].set_xlabel('projected Si–C / C–C'); ax[1].set_title('b  Which force field fits the image?')
    mv = track(frames, rep['a_cc_px'])
    if len(mv):
        ax[2].hist(np.clip(mv, 0, 3), bins=np.arange(0, 3.05, 0.1), color='tab:purple'); ax[2].axvline(1, color='k', ls='--', lw=2); ax[2].text(2.8, ax[2].get_ylim()[1] * 0.93, 'lost or ≥ 3 →', ha='right', fontsize=15)
    ax[2].set_xlabel('dopant move per frame (C–C bond lengths)'); ax[2].set_ylabel('count'); ax[2].set_title(f"c  Dopant motion ({len(mv)} steps)")
    plt.tight_layout(); plt.savefig(path, dpi=80); plt.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stack'); ap.add_argument('--nm-per-px', type=float); ap.add_argument('--out', default='report')
    ap.add_argument('--frames', type=int); A = ap.parse_args()
    S = load_stack(A.stack, A.frames); os.makedirs(A.out, exist_ok=True)
    rep, frames = analyze(S, A.nm_per_px)
    json.dump(rep, open(os.path.join(A.out, 'report.json'), 'w'), indent=1, default=float)
    np.save(os.path.join(A.out, 'atoms.npy'), np.array(frames, dtype=object), allow_pickle=True)
    figure(S, frames, rep, os.path.join(A.out, 'report.png'))
    print(json.dumps(rep, indent=1, default=float))
