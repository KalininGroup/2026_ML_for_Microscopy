"""Per-case features for challenge 1.10 (sample / instrument / beam), as used by the final LR model.

    python features.py DATA_DIR OUT.csv [--labels LABELS.csv] [--split dev|test|all]

DATA_DIR has the organizers' layout: cases.csv + series/*.npz (frames: 5 x N x N counts, stage_nm: 5 x 2).
One row per case. Columns the model uses:

  hot         detector hot pixels that persist in the last 2 raw frames (z > 3.5 vs 5x5 median)
  col         biggest NEW bright/dark column (column-mean vs its 5-column median, last frame minus first)
  drift       image shift left after undoing the logged stage move (phase correlation, px; 0 if a lattice makes it ambiguous)
  change      max |lambda_k - 1|, lambda = shot-noise-corrected block contrast of frame k / frame 0 (8x8 blocks)
  step_share  biggest single |step| of lambda over the sum of steps (1 = one jump then flat)
  mean_ratio  mean intensity last frame / first frame - 1 (kept in the csv for reference; NOT used by the model since 17 Dec)
  ratio_osc   Thon-ring ratio: for each neighbouring frame pair, log(P_k+1 / P_k) of the radial power spectrum
              (band 0.05-0.35 cycles/px, 12 rings), minus a straight-line trend, std of what is left; max over the 4 pairs.
              Dividing the spectra cancels the specimen's own structure, so only moved Thon rings (a focus change)
              make the ratio oscillate. (CTF/Thon rings: Rohou & Grigorieff 2015, CTFFIND4)
  phase_resid lattice phase residual: Bragg-peak phases after undoing the logged stage move AND the best rigid shift,
              max over frames 1-4 vs frame 0, in noise units. Up to 12 FFT peaks with power > 30x noise are picked
              from the image itself; fewer than 2 peaks -> 0 (usual for protein in ice). (GPA: Hytch et al. 1998)
  kV, dose    from cases.csv (dose = dose RATE, e/A^2/s)

All of this is copied from the team's experiment scripts (lambda_tree/lambda_features.py, lambda_tree/rule_list.py,
overnight/feature_scout/physics_feats.py, overnight/feature_scout2/physics_feats2.py) without changes to the maths.
"""
import argparse, csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, median_filter, uniform_filter

COLS = ['case', 'specimen', 'origin', 'kV', 'dose', 'hot', 'col', 'drift', 'change', 'step_share', 'mean_ratio',
        'phase_resid', 'n_peaks', 'ratio_osc']


# ---------------------------------------------------------------- registration helpers
def fshift(a, dx, dy):
    """Sub-pixel Fourier shift."""
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real


def stage_px(stage_nm, pixel_A):
    return stage_nm * 10 / pixel_A


def crop_margin(px):
    return min(int(np.ceil(np.abs(px - px[0]).max())) + 2, 40)


# ---------------------------------------------------------------- drift, defects, mean ratio
def residual_shift(a, b):
    """Shift left between two registered frames (phase correlation); 0 if a lattice makes it ambiguous."""
    Fq = np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean()))
    c = np.fft.ifft2(Fq / (np.abs(Fq) + 1e-9)).real
    if max(c[y, x] for y in (-1, 0, 1) for x in (-1, 0, 1)) >= 0.5 * c.max():
        return 0.0
    y, x = np.unravel_index(c.argmax(), c.shape); n = a.shape[0]
    return float(np.hypot((x + n / 2) % n - n / 2, (y + n / 2) % n - n / 2))


def defects(raw):
    z = np.stack([f / (median_filter(f, 5) + 1) for f in raw])
    hot = z > 3.5
    col = np.stack([np.abs(f.mean(0) / median_filter(f.mean(0), 5) - 1) for f in raw])
    return dict(hot=int((hot[-2] & hot[-1]).sum()), col=float((col[-1] - col[0]).max()))


def drift_and_mean_ratio(raw, px):
    reg = np.stack([fshift(a, *(p - px[0])) for a, p in zip(raw, px)])   # undo logged stage moves (sub-pixel)
    t = crop_margin(px); reg = reg[:, t:-t, t:-t]
    return dict(drift=max(residual_shift(reg[0], r) for r in reg[1:]),
                mean_ratio=float(reg[-1].mean() / reg[0].mean() - 1))


# ---------------------------------------------------------------- contrast lambda (change, step_share)
def contrast_curve(raw, px, b=8):
    """lambda_k = atom contrast of frame k / frame 0. Contrast = sqrt(block variance - block mean) summed over 8x8 blocks.
    Whole-pixel shifts only: sub-pixel interpolation smooths shot noise and would fake a contrast loss."""
    d = np.rint(px - px[0]).astype(int)
    reg = np.stack([np.roll(a, (dy, dx), axis=(0, 1)) for a, (dx, dy) in zip(raw, d)])
    t = crop_margin(px); reg = reg[:, t:-t, t:-t]
    h = (reg.shape[1] // b) * b
    blk = reg[:, :h, :h].reshape(len(reg), h // b, b, h // b, b).transpose(0, 1, 3, 2, 4).reshape(len(reg), -1, b * b)
    sig = np.clip(blk.var(-1) - blk.mean(-1), 0, None).sum(-1)
    return np.sqrt(sig / (sig[0] + 1e-9))


# ---------------------------------------------------------------- phase residual (Bragg peaks)
def bragg_tables(raw, px):
    n = raw.shape[1]; w = np.outer(np.hanning(n), np.hanning(n)); w2 = (w ** 2).sum()
    F = np.stack([np.fft.fft2((f - f.mean()) * w) for f in raw]); noise = raw.mean() * w2
    f = np.fft.fftfreq(n); fy, fx = np.meshgrid(f, f, indexing='ij'); r = np.hypot(fx, fy)
    Pm = (np.abs(F) ** 2).mean(0)
    loc = (Pm == maximum_filter(Pm, 5, mode='wrap')) & (r > 0.04) & (r < 0.45) & ((fy > 0) | ((fy == 0) & (fx > 0)))
    idx = np.argwhere(loc & (Pm / noise > 30))
    if len(idx) < 2: return None
    idx = idx[np.argsort(-(Pm / noise)[idx[:, 0], idx[:, 1]])[:12]]
    G = np.stack([fx[idx[:, 0], idx[:, 1]], fy[idx[:, 0], idx[:, 1]]], 1)
    A = []
    for k in range(len(raw)):
        a = []
        for i, j in idx:
            ii = (np.arange(i - 1, i + 2) % n)[:, None]; jj = (np.arange(j - 1, j + 2) % n)[None, :]
            a.append((np.abs(F[k][ii, jj]) ** 2).sum() - 9 * noise)
        A.append(np.clip(a, noise, None))
    sd = np.sqrt(9 * noise / np.array(A))                       # noise of the phase/log-amplitude (approx.)
    ph = np.angle(np.stack([F[k][idx[:, 0], idx[:, 1]] for k in range(len(raw))]))
    return dict(G=G, sd=sd, ph=ph, px=px)


def phase_resid_pair(t, a, b):
    G, sd, ph, px = t['G'], t['sd'], t['ph'], t['px']
    s2 = np.sqrt(sd[a] ** 2 + sd[b] ** 2)
    d = np.angle(np.exp(1j * (ph[b] - ph[a] - 2 * np.pi * G @ (px[b] - px[a]))))   # remove the logged stage move
    wgt = 1 / s2
    sft, *_ = np.linalg.lstsq((2 * np.pi * G) * wgt[:, None], -d * wgt, rcond=None)  # best rigid shift
    rr = np.angle(np.exp(1j * (d + 2 * np.pi * G @ sft)))
    return float(np.sqrt(np.mean((rr / s2) ** 2)))


def phase_resid(raw, px):
    t = bragg_tables(raw, px)
    if t is None: return 0.0, 0
    return max(phase_resid_pair(t, 0, k) for k in range(1, len(raw))), len(t['G'])


# ---------------------------------------------------------------- one case
# ---------------------------------------------------------------- Thon-ring ratio (focus change)
def ratio_osc(raw, px):
    """Max over frame pairs of the detrended std of the radial log power-spectrum ratio (whole-pixel registration)."""
    d = np.rint(px - px[0]).astype(int)
    reg = np.stack([np.roll(a, (dy, dx), axis=(0, 1)) for a, (dx, dy) in zip(raw, d)])
    t = crop_margin(px); reg = reg[:, t:-t, t:-t]
    n = reg.shape[1]; w = np.outer(np.hanning(n), np.hanning(n))
    P = [np.fft.ifftshift(uniform_filter(np.fft.fftshift(np.abs(np.fft.fft2((a - a.mean()) * w)) ** 2), 3)) for a in reg]
    f = np.fft.fftfreq(n); fy, fx = np.meshgrid(f, f, indexing='ij'); r = np.hypot(fx, fy)
    band = (r > 0.05) & (r < 0.35); bins = np.digitize(r[band], np.linspace(0.05, 0.35, 13))
    osc = []
    for k in range(len(reg) - 1):
        L = np.log(P[k + 1][band] / P[k][band]); L -= L.mean()
        prof = np.array([L[bins == b].mean() for b in range(1, 13) if (bins == b).any()]); x = np.arange(len(prof))
        osc.append(float((prof - np.polyval(np.polyfit(x, prof, 1), x)).std()))
    return max(osc)


def case_features(frames, stage_nm, pixel_A):
    raw = frames.astype(np.float64); px = stage_px(stage_nm, pixel_A)
    out = defects(raw)
    out.update(drift_and_mean_ratio(raw, px))
    lam = contrast_curve(raw, px); steps = np.abs(np.diff(lam))
    out.update(change=float(np.abs(lam - 1).max()), step_share=float(steps.max() / (steps.sum() + 1e-9)))
    out['phase_resid'], out['n_peaks'] = phase_resid(raw, px)
    out['ratio_osc'] = ratio_osc(raw, px)
    return out


def _one(job):
    data, c, origin = job
    z = np.load(Path(data) / c['file'])
    f = case_features(z['frames'], z['stage_nm'], float(c['pixel_A']))
    return dict(case=c['case'], specimen=c['specimen'], origin=origin, kV=float(c['kV']),
                dose=float(c['dose_e_per_A2_per_s']), **f)


def compute(data_dir, labels_csv=None, split='all', workers=4):
    data_dir = Path(data_dir)
    labels = {r['case']: r['origin'] for r in csv.DictReader(open(labels_csv))} if labels_csv else {}
    jobs = []
    for c in csv.DictReader(open(data_dir / 'cases.csv')):
        if split != 'all' and c.get('split') != split: continue
        if labels and c['case'] not in labels: continue   # labels given -> labelled cases only
        jobs.append((str(data_dir), c, labels.get(c['case'], '')))
    with Pool(workers) as p:
        return p.map(_one, jobs)


def write_csv(rows, path):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader()
        for r in rows: w.writerow({k: (f'{r[k]:.6g}' if isinstance(r[k], float) else r[k]) for k in COLS})


def read_csv(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in COLS[3:]: r[k] = float(r[k])
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_dir'); ap.add_argument('out_csv')
    ap.add_argument('--labels'); ap.add_argument('--split', default='all', choices=['all', 'dev', 'test'])
    a = ap.parse_args()
    rows = compute(a.data_dir, a.labels, a.split); write_csv(rows, a.out_csv); print(len(rows), 'cases ->', a.out_csv)
