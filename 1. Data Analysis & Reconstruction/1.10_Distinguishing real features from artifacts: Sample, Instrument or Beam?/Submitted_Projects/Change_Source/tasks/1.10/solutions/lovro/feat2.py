import csv, numpy as np
from scipy.ndimage import median_filter, gaussian_filter
from feats import polar_psd
from pathlib import Path
D = str(Path(__file__).resolve().parent.parent / 'tv' / 'TEM-view-hackathon-2026' / 'challenges' / '05-sample-instrument-beam' / 'data')
cases = {c['case']: c for c in csv.DictReader(open(D + '/cases.csv'))}
labels = {r['case']: r['origin'] for r in csv.DictReader(open(D + '/dev_labels.csv'))}

def fshift(a, dx, dy):
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real

def beam_rule(c):
    sp, kv, dr = c['specimen'], float(c['kV']), float(c['dose_e_per_A2_per_s'])
    if sp == 'mof': return True
    if sp == 'gr': return kv > 86
    if sp == 'bio': return dr * 10 > 12      # dose over the 10 s series vs ~10-20 e/A^2 critical dose
    return False

NFRAMES = 5
def load(k):
    c = cases[k]; d = np.load(D + '/' + c['file'])
    return c, d['frames'][:NFRAMES].astype(float), d['stage_nm'][:NFRAMES] * 10 / float(c['pixel_A'])

def local_shift(a, b, R=4):
    """residual shift of b relative to a, searched within R px (lattice-safe), sub-pixel by parabola"""
    A = np.fft.fft2(a - a.mean()); B = np.fft.fft2(b - b.mean())
    c = np.fft.ifft2(A * np.conj(B)).real
    c = np.fft.fftshift(c); n = c.shape[0] // 2
    w = c[n - R:n + R + 1, n - R:n + R + 1]
    y, x = np.unravel_index(w.argmax(), w.shape)
    def par(m, z, p): d = m - 2 * z + p; return 0 if d == 0 else 0.5 * (m - p) / d
    dy = par(*(w[y - 1:y + 2, x] if 0 < y < 2 * R else [0, 1, 0])); dx = par(*(w[y, x - 1:x + 2] if 0 < x < 2 * R else [0, 1, 0]))
    return np.array([x - R + dx, y - R + dy]), (x in (0, 2 * R) or y in (0, 2 * R))

def features(k):
    c, f, px = load(k); n = f.shape[1]
    f = f / f.mean((1, 2), keepdims=True)
    rel = px - px[0]
    t = int(np.ceil(np.abs(rel).max())) + 6; t = min(t, 40)
    reg = np.stack([fshift(a, *r) for a, r in zip(f, rel)])          # specimen coords of frame 0
    crop = reg[:, t:-t, t:-t]
    sh = []; edge = []
    for i in range(1, 5):
        s, e = local_shift(gaussian_filter(crop[0], 1), gaussian_filter(crop[i], 1)); sh.append(s); edge.append(e)
    sh = np.array(sh)
    # consensus specimen and per-frame residual in detector coords
    med = np.median(reg, 0)
    res = np.stack([f[i] - fshift(med, *(-rel[i])) for i in range(5)])
    sig = np.sqrt(np.maximum(f.mean() / float(c['counts_per_px']), 1e-12))   # Poisson sigma in normalised units ~ 1/sqrt(counts)
    inner = slice(t, n - t)
    rz = res[:, inner, inner] / (np.sqrt(f[:, inner, inner] / float(c['counts_per_px'])) + 1e-9)
    hot_persist = int((rz.min(0) > 5).sum()); hot_any = int((rz > 8).sum())
    colres = res[:, inner, inner].mean(1)                                # per-frame column means of residual
    colz = np.abs(colres).max(1) / (np.median(np.abs(colres), 1) * 1.4826 + 1e-9)
    # one-pixel-sharp defects in raw frames, persistent across frames
    hp = np.stack([a / (median_filter(a, 3) + 1e-9) for a in f])
    hot_raw = int((hp.min(0) > 2.0).sum())
    colraw = np.stack([a.mean(0) / median_filter(a.mean(0), 5) - 1 for a in f])
    colraw_persist = float(np.abs(colraw).min(0).max())
    L = np.array([polar_psd(a)[0] for a in f]); cnt = polar_psd(f[0])[1]
    dpsd = [float(np.mean((L[i + 1] - L[i]) ** 2 * np.maximum(cnt, 1)) / 2) for i in range(4)]
    return dict(c=c, sh=sh, drift=float(np.abs(sh).max()), edge=any(edge), hot_persist=hot_persist, hot_any=hot_any,
                colz=float(colz.max()), hot_raw=hot_raw, colraw=colraw_persist, dpsd=dpsd, means=f.mean((1, 2)))
