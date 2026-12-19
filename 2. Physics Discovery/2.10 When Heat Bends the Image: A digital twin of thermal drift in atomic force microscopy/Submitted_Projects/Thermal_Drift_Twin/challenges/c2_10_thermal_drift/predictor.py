"""Simulated test of drift compensation from a temperature log. Truth = our twin, with air exchange that follows
temperature, plus a random drift that no thermometer sees. Fit on programme A, test on programme B."""
import json, os, sys
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from twin import Twin, HERE, IX, draw, nominal, programme
DT = 10.; tA = np.arange(0, 8 * 3600, DT); tB = np.arange(0, 8 * 3600, DT)
PA = [(0, 25), (60, 25), (67, 60), (127, 60), (134, 25), (260, 25), (270, 45), (330, 45), (334, 25), (9999, 25)]              # at most 60 C
PB = [(0, 25), (50, 25), (60, 45), (105, 45), (108, 75), (198, 75), (207, 30), (9999, 30)]                                       # other rates, holds, 75 C
ROOM = {'A': [(0, 22), (120, 22.4), (200, 22.2), (215, 21.4), (300, 22.3), (9999, 22.6)], 'B': [(0, 22.3), (90, 22), (260, 22.6), (290, 21.3), (330, 21.9), (9999, 22.3)]}
OBS = 1.0                                                          # nm, error of one position reading (one every 10 s before a scan)
WANDER, TWANDER = 0.4, 1200.                                        # nm/min and s: drift without a thermal cause, size of the scatter in the measured record at rest


def lp(x, tau):
    y = np.empty_like(x); y[0] = x[0]; a = 1 - np.exp(-DT / tau)
    for i in range(1, len(x)): y[i] = y[i-1] + a * (x[i] - y[i-1])
    return y


def record(w, t, pts, room, rng):
    T = w.run(t, programme(t, room), programme(t, pts)); d = w.drift(T); v = np.zeros((len(t), 3)); a = np.exp(-DT / TWANDER)
    for i in range(1, len(t)): v[i] = a * v[i-1] + WANDER * np.sqrt(1 - a * a) * rng.normal(size=3)
    S = np.column_stack([w.sensors(T, rng), programme(t, room) + rng.normal(0, .03, len(t)), T[:, IX['head']] + rng.normal(0, .03, len(t))])
    return d + np.cumsum(v, 0) * DT / 60, S, d


def features(S, tau, use):
    t1, t2, t3 = np.exp(tau); F = []
    if 'stage' in use: F += [lp(S[:, 0], 30.), lp(S[:, 0], t1), lp(S[:, 0], t2)]
    if 'foot' in use: F += [lp(S[:, 2], 60.), lp(S[:, 3], 60.), lp(S[:, 3], t2)]
    if 'room' in use: F += [lp(S[:, 4], t3)]
    if 'head' in use: F += [lp(S[:, 5], 60.)]
    F = np.column_stack(F); return F - F[0]


def train(d, S, use):
    sd = d.std(0); D = (d - d.mean(0)) / sd; sub = slice(None, None, 6)
    def solve(tau):
        F = features(S, tau, use); m, s = F.mean(0), F.std(0) + 1e-9; Z = np.column_stack([(F - m) / s, np.linspace(-1, 1, len(F))])[sub]
        c = np.linalg.solve(Z.T @ Z + 1e-4 * len(Z) * np.eye(Z.shape[1]), Z.T @ D[sub]); return c, m, s, np.mean((Z @ c - D[sub])**2)
    best = None
    for x0 in ([200, 1500, 3000], [600, 5000, 3000]):
        o = minimize(lambda q: solve(np.clip(q, np.log(20), np.log(40000)))[3], np.log(x0), method='Nelder-Mead', options=dict(maxiter=120, xatol=.05, fatol=1e-7))
        if best is None or o.fun < best.fun: best = o
    tau = np.clip(best.x, np.log(20), np.log(40000)); c, m, s, _ = solve(tau)
    return dict(tau=tau, gain=(c[:-1] / s[:, None]) * sd, use=use)


def predict(M, S):
    return features(S, M['tau'], M['use']) @ M['gain']


def line(y):                                         # slope and last value of a straight line through the readings
    n = np.arange(len(y)) - len(y) + 1.; p = np.polyfit(n, y, 1); return p[0], p[1]


WINS = (60., 120., 300., 600., 1200.)


def scans(d, obs, preds, T, window, rwin=None, every=600):
    """rms error over each scan of length T (s); position read during `window` s before, nothing during the scan."""
    k, w, rw = int(T / DT), int(window / DT), int((rwin or window) / DT); out = []
    for i in range(int(1800 / DT), len(d) - k, int(every / DT)):
        n = np.arange(1, k + 1)[:, None]; s0, y0 = line(obs[i - w + 1:i + 1]); tr = d[i + 1:i + k + 1]
        row = [tr - obs[i - 5:i + 1].mean(0), tr - y0 - s0 * n]
        for p in preds:
            sr, yr = line(obs[i - rw + 1:i + 1] - p[i - rw + 1:i + 1]); e = tr - p[i + 1:i + k + 1]
            row += [e - (obs[i - 5:i + 1] - p[i - 5:i + 1]).mean(0), e - yr - sr * n]
        out.append([np.sqrt((np.array(r)**2).mean(0)) for r in row])
    return np.array(out)                               # [scan, method, axis]


SETS = {'holder+room': ('stage', 'foot', 'room'), 'stage only': ('stage',), 'holder+room+head': ('stage', 'foot', 'room', 'head')}


def one(a):
    k, p = a; rng = np.random.default_rng(100 + k); w = Twin(p); dA, SA, _ = record(w, tA, PA, ROOM['A'], rng); dB, SB, _ = record(w, tB, PB, ROOM['B'], rng)
    r2 = np.random.default_rng(900 + k); q = draw(r2); pc = dict(p, **{n: q[n] for n in ('r_clamp_x', 'r_clamp_y', 'b_lever', 'f_lever', 'gap')})     # new sample and new tip after the fit
    dC, SC, _ = record(Twin(pc), tB, PB, ROOM['B'], r2); oC = dC + r2.normal(0, OBS, dC.shape)
    oA, oB = dA + rng.normal(0, OBS, dA.shape), dB + rng.normal(0, OBS, dB.shape); Ms = [train(oA, SA, u) for u in SETS.values()]; res = {}
    for T in (256., 1024.):
        pA = predict(Ms[0], SA)                                         # best windows for both rates, chosen on A
        win = min(WINS, key=lambda q: np.median(scans(dA, oA, [], T, q)[:, 1].sum(1))); rw = min(WINS, key=lambda q: np.median(scans(dA, oA, [pA], T, q)[:, 3].sum(1)))
        res[T] = (scans(dB, oB, [predict(M, SB) for M in Ms], T, win, rw), win, rw, scans(dC, oC, [predict(M, SC) for M in Ms], T, win, rw))
    return res, (dB, SB, predict(Ms[0], SB), np.exp(Ms[0]['tau'])) if k == 0 else None


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 30; rng = np.random.default_rng(5); P = [(0, nominal())] + [(k + 1, draw(rng)) for k in range(N)]
    with Pool(4) as pool: O = pool.map(one, P)
    names = ['no correction', 'straight line'] + [f'{s}{x}' for s in SETS for x in (', temperature only', ', temperature + last rate')]
    R = {'instruments': N, 'methods': names}; i0 = np.arange(int(1800 / DT), 10**5, 60)
    for T in (256., 1024.):
        for which, tag in ((0, ''), (3, 'NEW SAMPLE AND TIP, ')):
            E = np.array([o[0][T][which] for o in O[1:]]); tm = i0[:E.shape[1]] * DT / 60                                # [instrument, scan, method, axis]
            ramp = np.zeros(len(tm), bool); after = ramp.copy()
            for a, b in ((50, 60), (105, 108), (198, 207)): ramp |= (tm + T / 60 > a) & (tm < b + 10); after |= (tm >= b + 10) & (tm < b + 70)
            after &= ~ramp; acc = (tm + T / 60 > 270) & (tm < 350) & ~ramp & ~after; quiet = ~ramp & ~after & ~acc
            for nm, m in (('all scans', ramp | True), ('ramp inside the scan or ended less than 10 min before', ramp), ('started 10-70 min after a ramp', after), ('room dip and recovery (270-350 min)', acc), ('quiet', quiet)):
                L = np.sqrt((E[:, m][..., :2]**2).sum(-1)); r = {}
                for ax, Q in (('lateral', L), ('z', E[:, m][..., 2])):
                    med = np.sqrt((Q**2).mean(1)); r[ax] = {n: np.percentile(med[:, j], [50, 5, 95]).round(1).tolist() for j, n in enumerate(names)}
                    r[ax + ': instruments where holder+room beats the line (temperature only, with last rate)'] = [f'{int((med[:, j] < med[:, 1]).sum())} of {N}' for j in (2, 3)]
                R[f'{tag}{int(T)} s scans, {nm} ({int(m.sum())} per instrument): rms error nm, median [5-95 %] over instruments'] = r
        R[f'{int(T)} s: window of the line, window of the last rate (s)'] = [{str(int(q)): int(sum(o[0][T][j] == q for o in O[1:])) for q in WINS} for j in (1, 2)]
    dB, SB, pB, tau = O[0][1]; R['nominal tau (s)'] = tau.round(0).tolist()
    np.savez_compressed(os.path.join(HERE, 'results', 'predictor.npz'), t=tB, d=dB, S=SB, p=pB, E=np.array([o[0][1024.][0] for o in O]).astype('f4'), tm=i0[:O[0][0][1024.][0].shape[0]] * DT / 60)
    json.dump(R, open(os.path.join(HERE, 'results', 'predictor.json'), 'w'), indent=1); print(json.dumps(R, indent=1))
