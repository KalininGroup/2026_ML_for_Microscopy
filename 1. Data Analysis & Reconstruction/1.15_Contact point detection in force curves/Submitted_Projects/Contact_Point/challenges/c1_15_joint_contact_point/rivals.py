"""Two published classical rivals, written from the papers; nothing is trained.
rov()    ratio of variances (Gavara 2016, doi 10.1038/srep21267): the sample after which the curve varies most against before it
lever()  lever model after Morozov 2026 (doi 10.21122/2220-9506-2026-17-1-77-86): the pull-off force gives the attraction, the motion of the lever is integrated until the gap is zero; the surface height for
         which the measured deflection at that moment equals the computed one gives FIRST TOUCH. He trains a decision tree on such integrations to save time; here they are solved directly, which can only be
         better. Turning his contact deflection into a position is our step. Needs the way back (pull-off), so it cannot run on curves that stop before it."""
import itertools, numpy as np, warp as wp, methods
wp.config.quiet = True; wp.init(); R_TIP = 10.0
GRID_ROV = dict(N=(3, 4, 5, 8, 12, 16, 20, 30), w=(1, 3, 5, 7, 9, 11, 13)); GRID_LEVER = dict(a0=(.3, .5, 1., 2., 4., 8.), nsig=(1.5, 2, 3, 4, 6, 8, 12), dip=(20, 40, 70), look=(10, 20, 40, 70))          # dip = samples searched before the rise for the dip minimum, look = heights tried before it


def rov(x, N, w):
    y, sd = methods.flat(x, w); y = y.astype(np.float64); c1, c2 = (np.cumsum(np.pad(v, ((0, 0), (1, 0))), 1) for v in (y, y * y)); var = lambda i: (c2[:, i + N] - c2[:, i]) / N - ((c1[:, i + N] - c1[:, i]) / N) ** 2
    i = np.arange(135, min(301, y.shape[1] - N)); return i[(np.maximum(var(i + 1), 0) / (np.maximum(var(i - N), 0) + (.1 * sd[:, None]) ** 2 + 1e-12)).argmax(1)].astype(float)


def tune_rov(score):
    """score(settings) -> number, small is good. All of GRID_ROV; a best value at the end of a range is followed outwards, at most three steps (N not below 2, w stays odd and not below 1)"""
    G = {k: list(v) for k, v in GRID_ROV.items()}; seen = {}
    for step in range(4):
        for k in itertools.product(G['N'], G['w']):
            if k not in seen: seen[k] = score(dict(N=k[0], w=k[1]))
        N, w = min(seen, key=seen.get); more = False
        if N == max(G['N']): G['N'].append(int(1.5 * N)); more = True
        if N == min(G['N']) and N > 2: G['N'].insert(0, N - 1); more = True
        if w == max(G['w']): G['w'].append(w + 4); more = True
        if not more: break
    return seen[N, w], dict(N=N, w=w), step


@wp.kernel
def _approach(P: wp.array2d(dtype=wp.float32), zs: wp.array2d(dtype=wp.float32), first: wp.array(dtype=wp.int32), A: wp.array(dtype=wp.float32), w0: wp.array(dtype=wp.float32), Q: wp.array(dtype=wp.float32), a0: float, R: float, tc: wp.array2d(dtype=wp.float32), uc: wp.array2d(dtype=wp.float32)):
    i, c = wp.tid(); u = float(0.0); v = float(0.0); dt = 1.0 / 16.0; w = w0[i]; sp = float(1.0e6); t = float(-1.0); ut = float(0.0); i0 = first[i]
    for k in range(190 * 16):
        j = i0 + k // 16
        if j >= 306 or t >= 0.0: break
        a = float(k % 16) / 16.0; s = P[i, j] * (1.0 - a) + P[i, j + 1] * a + u - zs[i, c]
        if s <= 0.0:
            if k == 0: t = -2.0
            else: t = float(i0) + (float(k) - s / wp.min(s - sp, -1.0e-6)) / 16.0; ut = u
            break
        f = -A[i]
        if s > a0: f = -A[i] * 4.0 * a0 * a0 * R * R / (s * s * (s + 2.0 * R) * (s + 2.0 * R))
        if f < -A[i]: f = -A[i]
        sp = s; v = (v + dt * w * w * (f - u)) / (1.0 + dt * w / Q[i]); u = u + dt * v
    tc[i, c] = t; uc[i, c] = ut


def _prepare(x, P, ring):
    """ring = (period, Q), one pair or one per curve"""
    mu, sl, tm, sd = methods.baseline(x); t = np.arange(x.shape[1], dtype=np.float32); y = (x - mu[:, None] - sl[:, None] * (t[None] - tm)).astype(np.float32); s = methods._smooth(y, 5); n = len(x); pk = s[:, 200:400].argmax(1) + 200; A = -np.where(t[None] > pk[:, None], s, np.inf).min(1)
    per, q = (np.broadcast_to(np.asarray(v, np.float32), (n,)) for v in ring); return y, np.maximum(A, 1e-3).astype(np.float32), (2 * np.pi / per).astype(np.float32), q.astype(np.float32), np.ascontiguousarray(P[:, :320], dtype=np.float32)

def _solve(q, dip, a0, looks, device='cpu'):
    y, A, w0, Q, P = q; n = len(y); K = max(looks); idx = np.clip(dip.astype(int)[:, None] - np.arange(K, -1, -1)[None], 0, 318); z = np.take_along_axis(P + y[:, :320], idx, 1); wa = lambda v, t: wp.array(np.ascontiguousarray(v), dtype=t, device=device); tc, uc = (wp.zeros(z.shape, dtype=wp.float32, device=device) for _ in range(2))
    wp.launch(_approach, dim=z.shape, inputs=[wa(P, wp.float32), wa(z, wp.float32), wa(np.maximum(dip.astype(int) - 100, 5), wp.int32), wa(A, wp.float32), wa(w0, wp.float32), wa(Q, wp.float32), float(a0), R_TIP, tc, uc], device=device); tc, uc = tc.numpy(), uc.numpy()
    i = np.clip(tc, 0, 318.9).astype(int); f = np.clip(tc, 0, 318.9) - i; d = np.take_along_axis(y, i, 1) * (1 - f) + np.take_along_axis(y, i + 1, 1) * f - uc; ok = tc >= 0; out = {}
    d0, d1 = d[:, :-1], d[:, 1:]; g = np.where(d0 != d1, d0 / np.where(d0 != d1, d0 - d1, 1), 0.); T = tc[:, :-1] * (1 - g) + tc[:, 1:] * g; ch = ok[:, :-1] & ok[:, 1:] & (d0 * d1 <= 0) & (T <= dip[:, None])          # a touch after the dip is a false solution on the rising part
    for L in looks: c = ch[:, K - L:]; last = c.shape[1] - 1 - c[:, ::-1].argmax(1); has = c.any(1); out[L] = (np.where(has, T[:, K - L:][np.arange(n), last], dip), has)
    return out

def lever(x, P, ring, a0, nsig, dip, look):
    """first touch (samples) and whether the model had a solution not later than the dip (if not: the dip minimum)"""
    return _solve(_prepare(x, P, ring), methods.dip_min(x, nsig=nsig, look=dip), a0, (look,))[look]

def tune_lever(sets, score):
    """sets: list of (x, P, ring); score(list of positions) -> number, small is good. All combinations of GRID_LEVER; a best value at the end of a range is followed outwards, at most three steps.
    Returns the best settings, the best with his published a0 = 0.5 nm, and how often the range was extended"""
    q = [_prepare(*v) for v in sets]; G = {k: list(v) for k, v in GRID_LEVER.items()}; seen = {}; step = 0
    while True:
        for a0, ns, dp in itertools.product(G['a0'], G['nsig'], G['dip']):
            todo = tuple(L for L in G['look'] if (a0, ns, dp, L) not in seen)
            if todo:
                o = [_solve(v, methods.dip_min(w[0], nsig=ns, look=dp), a0, todo) for v, w in zip(q, sets)]
                for L in todo: seen[a0, ns, dp, L] = score([v[L][0] for v in o])
        b = min(seen, key=seen.get); new = [k for k, v, top in zip(('a0', 'nsig', 'dip', 'look'), b, (99, 99, 150, 100)) if v == max(G[k]) and v < top]; low = [k for k, v, end in zip(('a0', 'nsig', 'dip', 'look'), b, (.1, .7, 10, 3)) if v == min(G[k]) and v > end]
        if step == 3 or not (new or low): break
        for k in new: G[k].append(int(max(G[k]) * 1.5) if k in ('dip', 'look') else max(G[k]) * 1.5)
        for k in low: G[k].insert(0, int(min(G[k]) / 1.5) if k in ('dip', 'look') else min(G[k]) / 1.5)
        step += 1
    d = lambda k: dict(zip(('a0', 'nsig', 'dip', 'look'), k)); p = min((k for k in seen if k[0] == .5), key=seen.get); return (seen[b], d(b)), (seen[p], d(p)), step
