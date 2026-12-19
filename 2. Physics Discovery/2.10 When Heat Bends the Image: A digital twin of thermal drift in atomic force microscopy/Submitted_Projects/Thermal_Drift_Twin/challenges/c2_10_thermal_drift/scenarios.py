"""Temperature step, switch-on, room step and daily cycle: drift rate, settling time, which component dominates. Truth = this simulation."""
import json, os, sys
import numpy as np
from multiprocessing import Pool
from scipy.stats import spearmanr
from twin import Twin, GROUPS, HERE, IX, NODES, draw, nominal, programme
from scan import LINE, N as LINES, SIZE
DT = 20.
LIM = (1.0, 0.2)                                     # nm/min; 0.2 = "less than 200 pm per minute" of a commercial data sheet


def cases():
    t = np.arange(0, 14 * 3600, DT); td = np.arange(0, 4 * 86400, 60.)
    return {'stage 25 to 60 C (10 K/min), hold': (t, 22., programme(t, [(0, 25), (30, 25), (33.5, 60), (9999, 60)]), 33.5, True),
            'room +1 K in 10 min': (t, programme(t, [(0, 22), (30, 22), (40, 23), (9999, 23)]), None, 40, True),
            'switch-on': (t, 22., None, 0, False),
            'daily cycle, 1 K peak to peak': (td, 22 + .5 * np.sin(2 * np.pi * td / 86400), None, 0, True)}


def one(p):
    w = Twin(p); out = {}
    for name, (t, room, st, t0, on) in cases().items():
        T = w.run(t, room, st, T0=None if on else np.full(len(NODES), 22.)); P = w.parts(T); Tx = P.sum(2); dt = (t[1] - t[0]) / 60
        v = np.gradient(Tx, dt, axis=0); a = np.abs(v); m = t / 60 >= t0; r = {}
        if 'daily' in name: m = t > 2 * 86400
        r['peak'] = a[m].max(0); r['total'] = np.ptp(Tx[m], axis=0); tm = t[m] / 60 - t0
        r['settle'] = [[float(tm[np.where(a[m][:, k] > L)[0][-1]]) if (a[m][:, k] > L).any() else 0. for k in range(3)] for L in LIM]
        if 'daily' not in name:
            r['rate at 10, 30, 60, 120, 240 min'] = [np.interp([10, 30, 60, 120, 240], tm, a[m][:, k]) for k in range(3)]
        vp = np.gradient(P, dt, axis=0); g = []                  # contribution of each component to the drift rate
        for tt in ((0.5, 10, 60, 240) if 'daily' not in name else (None,)):
            if tt is None: V = np.sqrt((vp[m]**2).mean(0))
            else: V = vp[m][np.argmin(abs(tm - tt))]
            Vx = np.array([[V[k, [IX[n] if n != 'lever' else -1 for n in ns]].sum() for ns in GROUPS.values()] for k in range(3)]); g.append(Vx)
        r['parts'] = np.array(g); out[name] = r
    return out


def height_error(p, waits=(0, 10, 60)):
    """20 K/min from 25 to 60 C, wait, 17 min scan: error of the recorded height (nm) on the line through the centre of each pad row, and at the end."""
    w = Twin(p); t = np.arange(0, 2.5 * 3600, 10.); up = 35 / 20; z = w.drift(w.run(t, 22., programme(t, [(0, 25), (30, 25), (30 + up, 60), (9999, 60)])))[:, 2]
    ts = np.array([150, 450, 750, SIZE]) / SIZE * LINES * LINE; return [np.interp((30 + up + m) * 60, t, z) - np.interp((30 + up + m) * 60 + ts, t, z) for m in waits]


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(2); P = [nominal()] + [draw(rng) for _ in range(N)]
    with Pool(4) as pool: O = pool.map(one, P); H = np.array(pool.map(height_error, P))
    R = {}; q = lambda a: np.percentile(np.array(a), [5, 50, 95], axis=0).round(2).tolist()
    for name in O[0]:
        S = [o[name] for o in O]; r = {}
        for k in ('peak', 'total', 'settle', 'rate at 10, 30, 60, 120, 240 min'):
            if k in S[0]: r[k] = {'nominal': np.round(S[0][k], 2).tolist(), '5-50-95 %': q([s[k] for s in S[1:]])}
        A = np.abs(np.array([s['parts'] for s in S])); top = A.argmax(-1); G = list(GROUPS); lab = ['0.5 min', '10 min', '60 min', '240 min'] if A.shape[1] > 1 else ['rms']
        r['largest contribution to the drift rate'] = {lb: {'xyz'[k]: {'nominal': G[top[0, i, k]], 'share of instruments': {G[j]: round(float(np.mean(top[1:, i, k] == j)), 2) for j in np.argsort(-np.bincount(top[1:, i, k], minlength=len(G)))[:3] if (top[1:, i, k] == j).any()}} for k in range(3)} for i, lb in enumerate(lab)}
        names = list(P[0]); rk = {}
        for k, key in ((1, 'y'), (2, 'z')):
            s = np.array([x['settle'][0][k] for x in S[1:]]); pk = np.array([x['peak'][k] for x in S[1:]])
            for nm, v in (('peak', pk), ('settling below 1 nm/min', s)):
                if np.ptp(v) > 0:
                    c = {n: spearmanr([p[n] for p in P[1:]], v)[0] for n in names}; rk[f'{nm}, {key}'] = {n: round(float(c[n]), 2) for n in sorted(c, key=lambda n: -abs(c[n]))[:4]}
        r['parameters that matter most (rank correlation)'] = rk; R[name] = r
    R['20 K/min to 60 C, then a 17 min scan: error of the recorded height (nm) on the three pad rows and at the end, by waiting time (min)'] = {
        str(m): {'nominal': H[0, j].round(1).tolist(), 'size, 50 and 95 % of the instruments': np.percentile(np.abs(H[1:, j]), [50, 95], axis=0).round(1).tolist()} for j, m in enumerate((0, 10, 60))}
    # heating rate and hold: drift during a 256 s scan started m minutes after the plateau is reached
    w = Twin(); sw = {}
    for rate in (1, 2, 5, 10, 20):
        t = np.arange(0, 6 * 3600, 10.); up = 35 / rate; d = w.drift(w.run(t, 22., programme(t, [(0, 25), (30, 25), (30 + up, 60), (9999, 60)])))
        sw[rate] = [[round(float(np.ptp(d[(t / 60 >= 30 + up + m) & (t / 60 <= 30 + up + m + 256 / 60)][:, k])), 1) for k in range(3)] for m in (0, 10, 30, 60, 120)]
    R['nominal: x,y,z range (nm) in a 256 s scan started 0, 10, 30, 60, 120 min after the plateau, by heating rate (K/min)'] = sw
    hs = {}
    for hold in (10, 30, 60, 180):
        t = np.arange(0, 7 * 3600, 10.); d = w.drift(w.run(t, 22., programme(t, [(0, 25), (30, 25), (37, 60), (37 + hold, 60), (44 + hold, 25), (9999, 25)])))
        hs[hold] = [[round(float(np.ptp(d[(t / 60 >= 44 + hold + m) & (t / 60 <= 44 + hold + m + 256 / 60)][:, k])), 1) for k in range(3)] for m in (10, 30, 60, 120)]
    R['nominal: the same after cooling back to 25 C, scan started 10, 30, 60, 120 min after the end of cooling, by hold at 60 C (min)'] = hs
    cyc = np.arange(0, 14 * 3600, 20.); one_c = [(0, 25), (30, 25), (37, 60), (97, 60), (107, 25)]; pts = [(m + 180 * k, T) for k in range(4) for m, T in one_c]; pts = sorted(set(pts)) + [(9999, 25)]
    d = w.drift(w.run(cyc, 22., programme(cyc, pts))); n = int(180 * 60 / 20); c = [d[k * n:(k + 1) * n] - d[k * n] for k in range(4)]
    R['nominal: four equal cycles of 3 h, largest difference from the fourth cycle (nm, x,y,z) and range of the fourth'] = [[np.abs(c[k] - c[3]).max(0).round(1).tolist() for k in range(3)], np.ptp(c[3], axis=0).round(1).tolist()]
    json.dump(R, open(os.path.join(HERE, 'results', 'scenarios.json'), 'w'), indent=1); print(json.dumps(R, indent=1))
