"""1.14: record fewer points per force curve, rebuild the rest, compare the physical quantities with those of the full curve.

Three ways to get one point in s from the stored 612-point curve:
  drop    keep every s-th stored sample (no filter: what "use fewer points" means if nothing else is changed)
  filter  low-pass first, then keep every s-th sample (an anti-alias filter: 20 s + 1 tap FIR, cut-off at the new Nyquist frequency)
  mean    average over s samples around each kept point (a digitiser that integrates)
Four ways to rebuild the 612 points: linear, cubic spline (the simple baselines), PCA basis, small CNN. PCA and CNN are fitted separately for each way of
recording. 'CNN, no-filter training' = the network trained on dropped samples and used on filtered ones (the mistake one makes by not knowing the digitiser).

All 7 maps show the SAME place of the sample (../c1_13_15_wavemode_report/robustness.py), so holding out files is not enough. Default split 'place':
training and validation pixels come from the left side of the maps, test pixels from the right side, with a gap, so no object is in both.
'map' = the split by file only, for comparison.

Usage: python run_recon.py [--steps 4,8,16,32] [--split place|map] [--seeds 3] [--ntrain 12000] [--ntest 4000]   -> recon_<split>.json in FORCE_OUT"""
import argparse, json, os, sys, time, numpy as np
CH = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, CH + '/c1_13_force_segmentation/forcelib'); sys.path.insert(0, CH + '/c1_15_contact_point')
from fio import *; import feat, methods, calib
from scipy.interpolate import CubicSpline
from scipy.signal import firwin

TRAIN, VAL, TEST = [0, 2, 3, 4], 5, [1, 6]
# columns (pixels of 512) of the split by place: {map size in um: (training and validation up to, test from)}. The maps are shifted by up to 45 pixels
# against each other, and the 5 um maps lie between columns 190 and 330 of the 20 um maps, so these ranges never share an object.
PLACE = {20: (185, 335), 5: (230, 330)}
ACQ = ('drop', 'filter', 'mean'); SC = 30.0


# ---------------- recording ----------------
def kernel(s, acq):
    """symmetric filter of one way of recording, as a circular kernel of 612 samples (a curve is one period of a periodic motion)"""
    if acq == 'drop' or s == 1: return None
    h = np.r_[0.5, np.ones(s - 1), 0.5] / s if acq == 'mean' else firwin(20 * s + 1, 1.0 / s, window='hamming')
    k = np.zeros(NPTS); np.add.at(k, (np.arange(len(h)) - len(h) // 2) % NPTS, h); return k

def record(x, s, acq):
    """the curve as the slower digitiser would see it, still on 612 samples (only the samples known(s) are then used)"""
    k = kernel(s, acq)
    return x if k is None else np.fft.irfft(np.fft.rfft(x, axis=-1) * np.fft.rfft(k), NPTS, axis=-1).astype(np.float32)

def known(s):
    return np.unique(np.append(np.arange(0, NPTS, s), NPTS - 1))


# ---------------- rebuilding ----------------
def interp(y, kn, kind):
    t = np.arange(NPTS)
    if kind == 'linear': return np.stack([np.interp(t, kn, r) for r in y[:, kn]]).astype(np.float32)
    return CubicSpline(kn, y[:, kn], axis=1)(t).astype(np.float32)

def pca_fit(X, K=80):
    mu = X.mean(0); _, s, vt = np.linalg.svd((X - mu)[:20000], full_matrices=False); return mu, vt[:K].T, s[:K] ** 2 / min(len(X), 20000)

def pca_rec(y, kn, P, sig, s, acq):
    """least squares on the recorded points; the basis passes through the same filter as the data, so the answer is the unfiltered curve"""
    mu, U, var = P; Uk = record(U.T, s, acq).T[kn]; A = Uk.T @ Uk / sig ** 2 + np.diag(1 / var)
    return (mu + (U @ np.linalg.solve(A, Uk.T @ (y[:, kn] - record(mu, s, acq)[kn]).T / sig ** 2)).T).astype(np.float32)

def make_net(torch, c=32):
    nn = torch.nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.i = nn.Conv1d(2, c, 9, padding=4)
            self.b = nn.ModuleList([nn.Conv1d(c, c, 9, padding=4 * d, dilation=d) for d in (1, 2, 4, 8, 1)]); self.o = nn.Conv1d(c, 1, 9, padding=4)
        def forward(self, z):
            h = torch.relu(self.i(z))
            for b in self.b: h = h + torch.relu(b(h))
            return self.o(h)[:, 0]
    return Net()

def cnn_in(torch, lin, kn, dev):
    mk = np.zeros_like(lin); mk[:, kn] = 1; return torch.tensor(np.stack([lin / SC, mk], 1), device=dev)

def cnn_train(X, kn, s, acq, seed, epochs=12):
    """input: linear interpolation of the recorded points and the mask of their positions; output: correction towards the full curve"""
    import torch; dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(seed); torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 3)))
    net = make_net(torch).to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3); N = len(X)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (N // 128 + 1))
    L = interp(record(X, s, acq), kn, 'linear'); I = cnn_in(torch, L, kn, dev); Y = torch.tensor((X - L) / SC, device=dev)
    for _ in range(epochs):
        net.train(); perm = torch.randperm(N, device=dev)
        for i in range(0, N, 128):
            b = perm[i:i + 128]; loss = ((net(I[b]) - Y[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net

def cnn_rec(net, y, kn):
    import torch; dev = next(net.parameters()).device; L = interp(y, kn, 'linear'); net.eval(); I = cnn_in(torch, L, kn, dev)
    with torch.no_grad(): return L + np.concatenate([net(I[i:i + 1024]).cpu().numpy() for i in range(0, len(I), 1024)]) * SC


# ---------------- physical quantities ----------------
def quantities(x, m, cal):
    """from curves x (deflection minus free wave, nm), on the calibrated height axis of ../c1_13_force_segmentation"""
    fw = (m.fw * m.nm_per_count).astype(np.float32); F = feat.features(((x + fw[None]) / np.float32(m.nm_per_count)).astype(np.float32), m, cal)
    return dict(slope=F['slope'], adhesion_nN=F['adh0'] * m.k, peak_nN=F['peak0'] * m.k, dissipation_aJ=F['diss_cal'], contact_sample=methods.threshold(x[:, :feat.IA + 1]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--steps', default='4,8,16,32'); ap.add_argument('--split', default='place', choices=('place', 'map'))
    ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--ntrain', type=int, default=12000); ap.add_argument('--ntest', type=int, default=4000); a = ap.parse_args()
    t0 = time.time(); rng = np.random.default_rng(0); FI = files(); P_ = lambda *v: print(*v, flush=True)

    def load(fi, n, side, seg=0, pick=None):
        """n random pixels of one side; pick = the same pixels again (for the backward scan)"""
        m = Map(FI[fi], seg); lo, hi = PLACE[int(round(m.size_um))]; c0, c1 = (0, 512) if a.split == 'map' else ((0, lo) if side == 'train' else (hi, 512))
        if pick is None:
            rows = np.sort(rng.choice(512, 120, replace=False)); pick = (rows, rng.choice(120 * (c1 - c0), n, replace=False))
        R = np.concatenate([m.rows(r, r + 1)[0][c0:c1] for r in pick[0]])[pick[1]]; return m, feat.to_x(R, m)[1], pick

    X = np.concatenate([load(f, a.ntrain // len(TRAIN), 'train')[1] for f in TRAIN]); V = load(VAL, a.ntest, 'train')[1]; B = pca_fit(X)
    out = dict(split=a.split, seeds=a.seeds, rows=[], size={}, repeat={}); te = {}
    for f in TEST:
        m, x, pick = load(f, a.ntest, 'test'); cal = calib.load(OUT, f); q = quantities(x, m, cal); te[f] = (m, x, cal, q)
        mb, xb, _ = load(f, a.ntest, 'test', 1, pick); qb = quantities(xb, mb, cal)
        out['size'][f] = {k: float(np.nanmedian(np.abs(v))) for k, v in q.items()}                      # typical size of each quantity
        out['repeat'][f] = {k: float(np.nanmedian(np.abs(v - qb[k]))) for k, v in q.items()}             # change between the two scans of the same pixel
        P_('test map %d: %d curves; typical size' % (f, len(x)), {k: round(v, 3) for k, v in out['size'][f].items()}, '| forward-backward change', {k: round(v, 3) for k, v in out['repeat'][f].items()})
    P_('training curves %d, split by %s, %.0f s' % (len(X), a.split, time.time() - t0))
    for s in [int(v) for v in a.steps.split(',')]:
        kn = known(s); P_('\n=== 1 point in %d: %d of %d points' % (s, len(kn), NPTS)); nets = {}
        for acq in ACQ:
            yv = record(V, s, acq); sg = min((float(np.sqrt(((pca_rec(yv, kn, B, g, s, acq) - V) ** 2).mean())), g) for g in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2))[1]
            nets[acq] = [cnn_train(X, kn, s, acq, sd) for sd in range(a.seeds)]
            for f in TEST:
                m, x, cal, q0 = te[f]; y = record(x, s, acq)
                recs = {'linear': [interp(y, kn, 'linear')], 'cubic spline': [interp(y, kn, 'cubic')], 'PCA': [pca_rec(y, kn, B, sg, s, acq)], 'CNN': [cnn_rec(n, y, kn) for n in nets[acq]]}
                if acq != 'drop': recs['CNN, no-filter training'] = [cnn_rec(n, y, kn) for n in nets['drop']]
                for name, rs in recs.items():
                    E = []
                    for r in rs:
                        q = quantities(r, m, cal); E.append([float(np.sqrt(((r - x) ** 2).mean()))] + [float(np.nanmedian(np.abs(q[k] - q0[k]))) for k in q0])
                    E = np.array(E); row = dict(step=s, points=len(kn), recording=acq, map=f, method=name, **{k: [float(E[:, i].mean()), float(E[:, i].min()), float(E[:, i].max())] for i, k in enumerate(['rmse_nm', *q0])})
                    out['rows'].append(row); P_('  %-6s map %d %-24s' % (acq, f, name) + ' '.join('%s %.4f%s' % (k.split('_')[0], row[k][0], '' if len(rs) == 1 else ' (%.4f-%.4f)' % tuple(row[k][1:])) for k in ['rmse_nm', *q0]))
        json.dump(out, open(OUT + '/recon_%s.json' % a.split, 'w'), indent=1)
    P_('total %.0f s' % (time.time() - t0))


if __name__ == '__main__': main()
