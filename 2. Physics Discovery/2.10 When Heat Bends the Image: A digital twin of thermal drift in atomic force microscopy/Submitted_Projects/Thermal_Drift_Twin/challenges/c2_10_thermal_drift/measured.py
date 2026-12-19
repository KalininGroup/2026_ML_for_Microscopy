"""Twin and predictor against published measurements (digitised curves in measured/)."""
import json, os
import numpy as np
from scipy.optimize import curve_fit, least_squares
from scipy.signal import medfilt
from twin import Twin, HERE, IX, draw, nominal
R = {}
rd = lambda f: np.genfromtxt(os.path.join(HERE, 'measured', f), delimiter=',', skip_header=2)
room, Y, X = rd('bruker_fig7_room.csv'), rd('bruker_fig7_y.csv'), rd('bruker_fig7_x.csv')
room[:, 2] = medfilt(room[:, 2], 5); DT = 1 / 60                                    # grid: one minute, in hours
tr = np.arange(.1, 21.2, DT); Tr = np.interp(tr, *room[room[:, 0] < 3][:, 1:].T)     # hours 0-21: fit
R3 = room[room[:, 0] == 3]; te = np.arange(R3[0, 1], R3[-1, 1], DT); Te = np.interp(te, *R3[:, 1:].T)   # hours 31-62: held out
rms = lambda v: float(np.sqrt(np.mean(np.square(v))))


def lowpass(T, tau, off=0.):
    out = np.empty_like(T); s = T[0] + off; a = 1 - np.exp(-DT / tau)
    for i, v in enumerate(T): s += a * (v - s); out[i] = s
    return out


def model(T, g, tau, off=0.):                      # drift rate (nm/min) of one body of gain g (nm/K) and time constant tau (h)
    return g * (T - lowpass(T, tau, off)) / tau / 60


def meas(D, seg, t):
    D = D[D[:, 0] == seg]; return np.where((t >= D[0, 1]) & (t <= D[-1, 1]), np.interp(t, D[:, 1], D[:, 2]), np.nan)


def fit(T, d, use):
    best = None
    for s in (-1, 1):
        for tau0 in (.2, 1, 5):
            o = least_squares(lambda q: (model(T, q[0] * 1000, np.exp(q[1]), q[2]) - d)[use], [s, np.log(tau0), 0], bounds=([-10, np.log(.03), -2], [10, np.log(50), 2]))
            if best is None or o.cost < best.cost: best = o
    return best.x[0] * 1000, float(np.exp(best.x[1])), float(best.x[2])


def scan_test(t, true, pred, horizon, track=10, every=10):
    """Error (nm, rms over the scan) when the drift is known until the scan starts and must be guessed during it."""
    out = []; k = int(horizon)
    for i in range(track, len(t) - k, every):
        if not np.isfinite(true[i - track:i + k]).all(): continue
        d = np.cumsum(true[i:i + k]); v = np.mean(true[i - track:i]); bias = v - np.mean(pred[i - track:i]); n = np.arange(1, k + 1); pd = np.cumsum(pred[i:i + k])
        out.append([rms(d), rms(d - v * n), rms(d - pd), rms(d - pd - bias * n), t[i]])
    return np.array(out)


if __name__ == '__main__':
    fine = {}
    for name, D in (('y', Y), ('x', X)):
        dtr, dte = meas(D, 1, tr), meas(D, 2, te); g, tau, off = fit(Tr, dtr, tr > 2); p = model(Te, g, tau); m = np.isfinite(dte)
        # spread of the fit: refit on 3-hour blocks drawn with repetition
        rng = np.random.default_rng(0); bl = ((tr - 2) // 3).astype(int); bs = []
        for _ in range(40):
            w = np.concatenate([np.where((bl == b) & (tr > 2))[0] for b in rng.choice(np.arange(0, 7), 7)]); bs.append(fit(Tr, dtr, w)[:2])
        sc = {h: scan_test(te, dte, p, h) for h in (10, 20, 30, 60)}
        steep = lambda s: (s[:, 4] > 43.5) & (s[:, 4] < 48)
        R[f'room log, {name}'] = {'gain_nm_per_K': g, 'tau_h': tau, 'gain_90pct': np.percentile([b[0] for b in bs], [5, 95]).tolist(), 'tau_90pct': np.percentile([b[1] for b in bs], [5, 95]).tolist(),
            'fit_rms': rms((model(Tr, g, tau, off) - dtr)[tr > 2]), 'fit_signal_rms': rms(dtr[tr > 2]), 'heldout_rms': rms((p - dte)[m]), 'heldout_signal_rms': rms(dte[m]),
            'heldout_r': float(np.corrcoef(p[m], dte[m])[0, 1]), 'peak_pred': float(p[m].max()), 'peak_meas': float(dte[m].max()),
            'scan_error_nm [none, linear, temperature, temperature+last rate]': {h: np.mean(s[:, :4], 0).round(1).tolist() for h, s in sc.items()},
            'same, starts 43.5-48 h (room transient)': {h: np.mean(s[steep(s), :4], 0).round(1).tolist() for h, s in sc.items()},
            'same, other starts': {h: np.mean(s[~steep(s), :4], 0).round(1).tolist() for h, s in sc.items()}, 'scans': {h: len(s) for h, s in sc.items()}}
        fine[name] = dict(te=te, meas=dte, pred=p, tr=tr, mtr=dtr, ptr=model(Tr, g, tau, off)); fine[name + '_scan'] = sc[30]
    # the other way round: fit on day 3, test on days 1-2 (two room transients)
    dy3, dy1 = meas(Y, 2, te), meas(Y, 1, tr); g, tau, off = fit(Te, np.nan_to_num(dy3), np.isfinite(dy3)); p = model(Tr, g, tau, off=0); m = tr > 2; dy = np.where(m, dy1, np.nan)
    R['room log, y, fitted on day 3, tested on days 1-2'] = {'gain': g, 'tau_h': tau, 'rms': rms((p - dy1)[m]), 'signal_rms': rms(dy1[m]), 'r': float(np.corrcoef(p[m], dy1[m])[0, 1]),
        'scan_error_nm': {h: np.mean(scan_test(tr, dy, p, h)[:, :4], 0).round(1).tolist() for h in (10, 20, 30, 60)}}
    # the physical twin on the same room log, never fitted: nominal instrument and 300 instruments from the ranges
    rng = np.random.default_rng(1); P = [nominal()] + [draw(rng) for _ in range(300)]; rt = []; loop = []; warm = []; stg = []
    allt = np.arange(.1, 62, 1 / 60); allT = np.interp(allt, np.r_[tr, te], np.r_[Tr, Te]); iT = np.isfinite(meas(Y, 2, allt))
    tw_t = np.arange(0, 12 * 3600, 60.)
    for p in P:
        w = Twin(p); d = w.drift(w.run(allt * 3600, allT, linear=True)); v = np.gradient(d, 1, axis=0); rt.append(v[iT][:, :2])
        E = w.E[:, :-1].sum(1) + w.E[:, -1]; loop.append(E)
        T = w.run(tw_t, 20., T0=np.full(len(w.C), 20.)); h = T[:, IX['head']] - 20; dz = w.drift(T)[:, 2]
        k63 = tw_t[np.argmax(h > .632 * h[150])] / 60; warm.append([k63, h[150], np.polyfit(h[:61], dz[:61] / 1000, 1)[0], np.polyfit(h[:61], w.drift(T)[:61, 1] / 1000, 1)[0]])
    rt, loop, warm = map(np.array, (rt, loop, warm))
    D = [meas(X, 2, allt)[iT], -meas(Y, 2, allt)[iT]]      # the patent does not say which way is positive: y is turned to our sign
    q = lambda a: np.percentile(a, [5, 50, 95], axis=0).round(2).tolist()
    # effective single time constant of the twin, obtained like that of the real instrument
    eff = [fit(Tr, np.interp(tr, allt[:-1], np.diff(Twin(p).drift(Twin(p).run(allt * 3600, allT, linear=True))[:, 1])), tr > 2)[:2] for p in P[:60]]
    R['twin not fitted, y'] = {'nominal_rms': rms(rt[0, :, 1] - D[1]), 'nominal_r': float(np.corrcoef(rt[0, :, 1], D[1])[0, 1]), 'peak measured': float(-D[1].min()), 'peak nominal': float(-rt[0, :, 1].min()), 'peak 5-50-95 %': q(-rt[1:, :, 1].min(1)),
        'one-body gain of twin: nominal, 5-50-95 %': [float(eff[0][0]), q([e[0] for e in eff[1:]])], 'one-body tau (h): nominal, 5-50-95 %': [eff[0][1], q([e[1] for e in eff[1:]])],
        'share of measured points inside the 5-95 % band': float(np.mean((D[1] > np.percentile(rt[1:, :, 1], 5, 0)) & (D[1] < np.percentile(rt[1:, :, 1], 95, 0)))), 'same within 1 nm/min': float(np.mean((D[1] > np.percentile(rt[1:, :, 1], 5, 0) - 1) & (D[1] < np.percentile(rt[1:, :, 1], 95, 0) + 1)))}
    R['uniform +1 K, nm: nominal and 5-50-95 % (x,y,z)'] = [loop[0].round(0).tolist(), q(loop[1:])]
    W = rd('euspen2010_warmup_T.csv'); f = lambda t, a, tau, c: c + a * (1 - np.exp(-t / tau)); pw, _ = curve_fit(f, W[:, 0], W[:, 1], [5, 20, 20])
    R['warm-up'] = {'measured rise K': pw[0], 'measured tau min': pw[1], 'fit rms K': float(np.std(W[:, 1] - f(W[:, 0], *pw))), 'measured um per K (z, x), read from fig. 2': [1.7, 1.75],
        'twin head: 63 % time min, rise K, z um/K, y um/K (nominal)': warm[0].round(2).tolist(), 'same, 5-50-95 %': q(warm[1:])}
    json.dump(R, open(os.path.join(HERE, 'results', 'measured.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(HERE, 'results', 'measured.npz'), t=allt[iT], lo=np.percentile(rt[1:], 5, 0), hi=np.percentile(rt[1:], 95, 0), nom=rt[0], x=D[0], y=D[1], te=te, Te=Te, scan60=scan_test(te, meas(Y, 2, te), fine['y']['pred'], 60), pred_y=fine['y']['pred'], pred_x=fine['x']['pred'], scan_y=fine['y_scan'], tr=tr, Tr=Tr, ytr=fine['y']['mtr'], ytrp=fine['y']['ptr'])
    print(json.dumps(R, indent=1))
