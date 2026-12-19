"""Four questions asked to our own result: is the straight line tuned, does the reading of the figure matter,
what happens in the hours left out, and how informative is the agreement of the twin that was not fitted."""
import json, os
import numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d
import measured as M, predictor as S
from twin import Twin, HERE, draw, nominal
R = {}; rms = M.rms; WIN = (5, 10, 20, 30, 60, 120)
TR3 = lambda t: (t > 43.5) & (t < 48)                                     # the room dip of day 3


def errors(t, v, p, h, start=60, every=10):
    """rms over each scan of h min, for: nothing, line by window, parabola by window, log, log + last rate by window; plus the start time."""
    out = []; n = np.arange(1, h + 1)
    for i in range(120, len(t) - h, every):
        if not np.isfinite(v[i - 120:i + h]).all(): continue
        d = np.cumsum(v[i:i + h]); q = np.cumsum(p[i:i + h]); row = [rms(d)]
        row += [rms(d - n * v[i - w:i].mean()) for w in WIN]
        for w in WIN[2:]:                                                  # rate that keeps changing as in the last w minutes
            a, b = np.polyfit(np.arange(-w, 0), v[i - w:i], 1); row.append(rms(d - n * b - a * n**2 / 2))
        row += [rms(d - q)] + [rms(d - q - n * (v[i - w:i] - p[i - w:i]).mean()) for w in WIN]
        out.append(row + [t[i]])
    return np.array(out)


NAMES = ['nothing'] + [f'line {w}' for w in WIN] + [f'parabola {w}' for w in WIN[2:]] + ['log'] + [f'log + last rate {w}' for w in WIN]


def real():
    Y, X = M.Y, M.X; y1, y3 = M.meas(Y, 1, M.tr), M.meas(Y, 2, M.te); y1 = np.where(M.tr > 2, y1, np.nan)
    use = M.tr > 2; g, tau, off = M.fit(M.Tr, M.meas(Y, 1, M.tr), use); m3 = np.isfinite(y3); g3, tau3, _ = M.fit(M.Te, np.nan_to_num(y3), m3)
    mean = lambda e, s=slice(None): dict(zip(NAMES, e[s, :-1].mean(0).round(1).tolist()))
    for h in (10, 30, 60):
        a, b = errors(M.tr, y1, M.model(M.Tr, g3, tau3), h), errors(M.te, y3, M.model(M.Te, g, tau), h); s = TR3(b[:, -1])
        R[f'real y, {h} min, by window (min): days 1-2 (log fitted on day 3)'] = mean(a)
        R[f'real y, {h} min, day 3 (log fitted on days 1-2): dip'] = mean(b, s); R[f'real y, {h} min, day 3: rest'] = mean(b, ~s); R[f'real y, {h} min, day 3: all'] = mean(b)
        R[f'real y, {h} min: starts (days 1-2, dip, rest)'] = [len(a), int(s.sum()), int((~s).sum())]
        R[f'real y, {h} min: share of starts where the log is better than the 10 min line (dip, rest)'] = [round(float(np.mean(b[k, NAMES.index('log')] < b[k, NAMES.index('line 10')])), 2) for k in (s, ~s)]
    # reading error of the figure: shift in time (common to a trace), in level, scatter of each point, height of the cut peak
    rng = np.random.default_rng(0); out = []
    for _ in range(200):
        Yn = Y.copy(); Yn[:, 1] += rng.normal(0, .05); Yn[:, 2] += rng.normal(0, .1) + rng.normal(0, .2, len(Y)); k = Yn[:, 2] > 19; Yn[k, 2] += rng.uniform(0, 3)
        dT = rng.normal(0, .03, 2); Tn, Ten = M.Tr + dT[0], M.Te + dT[1]; Tn = Tn + gaussian_filter1d(rng.normal(0, 1, len(Tn)), 10) * .06; Ten = Ten + gaussian_filter1d(rng.normal(0, 1, len(Ten)), 10) * .06
        a, b = M.meas(Yn, 1, M.tr), M.meas(Yn, 2, M.te); g_, t_, _ = M.fit(Tn, np.nan_to_num(a), use & np.isfinite(a)); p = M.model(Ten, g_, t_); k = np.isfinite(b) & m3; e = errors(M.te, b, p, 30); s = TR3(e[:, -1]); j = [NAMES.index('line 10'), NAMES.index('log')]
        out.append([g_, t_, rms((p - b)[k]), *e[s][:, j].mean(0), *e[~s][:, j].mean(0)])
    R['reading error (200 repeats), 5-50-95 %: gain, tau, held-out rms, dip line, dip log, rest line, rest log'] = np.percentile(out, [5, 50, 95], axis=0).round(2).tolist()
    # hours 31.5-34: room and drift are both in the figure, but the 10 h before have no room record; the unknown start temperature is fitted
    v = M.meas(Y, 1, M.te); k = np.isfinite(v); off = np.linspace(-3, 3, 121); c = [rms((M.model(M.Te, g, tau, o) - v)[k]) for o in off]; o = off[int(np.argmin(c))]; p = M.model(M.Te, g, tau, 0.)
    R['hours 31.5-34, left out because the room record before is missing'] = {'minutes': int(k.sum()), 'measured mean rate': float(v[k].mean()), 'predicted, body at room temperature at the start': float(p[k].mean()), 'best start offset K': float(o), 'predicted with it': float(M.model(M.Te, g, tau, o)[k].mean()), 'rms with it': float(min(c)), 'last 30 min: measured, predicted with it': [float(v[k][-30:].mean()), float(M.model(M.Te, g, tau, o)[k][-30:].mean())]}
    R['real y, day 3: share of time below 1 and 2 nm/min'] = [round(float(np.mean(np.abs(y3[m3]) < L)), 2) for L in (1, 2)]
    z = M.te[m3]; w = z > 45.5; R['real y: hours after the peak (44.6 h) until the rate stays below 1, 2, 3 nm/min'] = [round(float(z[w & (np.abs(y3[m3]) > L)].max() - 44.6), 1) if (w & (np.abs(y3[m3]) > L)).any() else 0. for L in (1, 2, 3)]
    # how informative is the twin that was not fitted
    t = np.arange(.1, 62, 1 / 60); T = np.interp(t, np.r_[M.tr, M.te], np.r_[M.Tr, M.Te]); i = np.isfinite(M.meas(Y, 2, t)); y, x = -M.meas(Y, 2, t)[i], M.meas(X, 2, t)[i]
    rng = np.random.default_rng(1); P = [nominal()] + [draw(rng) for _ in range(300)]; P.append(dict(nominal(), L_over=.05)); V = []
    for p in P: w = Twin(p); V.append(np.gradient(w.drift(w.run(t * 3600, T, linear=True)), 1, axis=0)[i][:, :2])
    V = np.array(V); e = np.sqrt(((V[:, :, 1] - y)**2).mean(1)); pk = -V[:, :, 1].min(1); D = V[1:301]; yy = y; corr = np.array([np.corrcoef(a[:, 1], y)[0, 1] for a in V])
    R['twin not fitted, y, 300 instruments'] = {'rms of the measured signal': rms(y), 'rms error 5-50-95 %': np.percentile(e[1:301], [5, 50, 95]).round(2).tolist(), 'share with error below half the signal': float(np.mean(e[1:301] < rms(y) / 2)), 'share no better than predicting zero': float(np.mean(e[1:301] >= rms(y))),
        'share with peak within 20 % of 19.9': float(np.mean(abs(pk[1:301] / 19.9 - 1) < .2)), 'share with at least 90 % of points within 1 nm/min': float(np.mean((np.abs(D[:, :, 1] - y) < 1).mean(1) >= .9)), 'points within 1 nm/min, 5-50-95 % of instruments': np.percentile((np.abs(D[:, :, 1] - y) < 1).mean(1), [5, 50, 95]).round(2).tolist(),
        'correlation 5-50-95 %': np.percentile(corr[1:301], [5, 50, 95]).round(2).tolist(), 'nominal: rms, peak': [float(e[0]), float(pk[0])], 'tip 5 cm from the bridge as in the patent: rms, peak': [float(e[301]), float(pk[301])], 'x: rms of the signal, nominal rms, 5-50-95 %': [rms(x), rms(V[0, :, 0] - x), np.percentile(np.sqrt(((D[:, :, 0] - x)**2).mean(1)), [5, 50, 95]).round(2).tolist()]}
    one = [(tau_, rms((-M.model(T, -23e-6 * .05e9, tau_))[i] - y)) for tau_ in (.25, .5, 1, 2, 4)]
    R['no twin: 23e-6/K x 5 cm = 1150 nm/K and a guessed time constant (h): rms'] = {str(a): round(b, 2) for a, b in one}


def sim(a):
    """The line and a parabola at every window, per axis, on the test programme; and the choice made on the fitting programme."""
    k, p = a; rng = np.random.default_rng(100 + k); w = Twin(p); dA, SA, _ = S.record(w, S.tA, S.PA, S.ROOM['A'], rng); dB, SB, _ = S.record(w, S.tB, S.PB, S.ROOM['B'], rng)
    oA, oB = dA + rng.normal(0, S.OBS, dA.shape), dB + rng.normal(0, S.OBS, dB.shape); n = int(1024 / S.DT); out = []
    for d, o in ((dA, oA), (dB, oB)):
        E = []
        for i in range(180, len(d) - n, 60):
            f = np.arange(1, n + 1); tr = d[i + 1:i + n + 1]; row = []
            for deg in (1, 2):
                for win in S.WINS:
                    q = int(win / S.DT); c = np.polyfit(np.arange(q) - q + 1., o[i - q + 1:i + 1], deg); fit = sum(np.outer(f.astype(float)**(deg - j), c[j]) for j in range(deg + 1)); row.append(np.sqrt(((tr - fit)**2).mean(0)))
            E.append(row)
        out.append(np.array(E))
    return out


if __name__ == '__main__':
    real()
    rng = np.random.default_rng(5); P = [(k + 1, draw(rng)) for k in range(30)]
    with Pool(4) as pool: O = pool.map(sim, P)
    tm = (180 + 60 * np.arange(O[0][1].shape[0])) * S.DT / 60; end = tm + 1024 / 60; lab = [f'{s} {int(w)} s' for s in ('line', 'parabola') for w in S.WINS]
    def groups(ramps):
        r = np.zeros(len(tm), bool); a = r.copy()
        for u, v in ramps: r |= (end > u) & (tm < v + 10); a |= (tm >= v + 10) & (tm < v + 70)
        return r, a & ~r
    rB, aB = groups(((50, 60), (105, 108), (198, 207))); dip = (end > 270) & (tm < 350) & ~rB & ~aB; rA, aA = groups(((60, 67), (127, 134), (260, 270), (330, 334)))
    for name, m in (('10-70 min after a ramp', aB), ('room dip', dip), ('quiet', ~rB & ~aB & ~dip)):
        for ax, f in (('sideways', lambda E: np.sqrt((E[..., :2]**2).sum(-1))), ('height', lambda E: E[..., 2])):
            e = np.array([np.sqrt((f(o[1])[m]**2).mean(0)) for o in O]); mA = aA if 'ramp' in name else ~rA & ~aA; eA = np.array([np.sqrt((f(o[0])[mA]**2).mean(0)) for o in O])
            pick = e[np.arange(30), eA[:, :5].argmin(1)]; R[f'simulation, 17 min scans, {name}, {ax}: median nm by window'] = {**dict(zip(lab, np.median(e, 0).round(1).tolist())), 'line, window chosen for this case on the fitting programme': round(float(np.median(pick)), 1), 'line, best window with hindsight, per instrument': round(float(np.median(e[:, :5].min(1))), 1)}
    json.dump(R, open(os.path.join(HERE, 'results', 'robust.json'), 'w'), indent=1); print(json.dumps(R, indent=1))
