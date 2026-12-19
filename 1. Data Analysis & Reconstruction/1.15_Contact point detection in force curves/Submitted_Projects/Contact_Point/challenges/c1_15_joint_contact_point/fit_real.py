"""Fits the moving-lever simulator itself to real curves: an answer for the contact point that uses no network, and a test of whether the physics in the simulator can make the real curve at all.
Differential evolution over all the random numbers of lever_sim.draw(), a population of simulated curves for every real one. Offset, tilt and a part linear in the height are removed from both.
The same fit on simulated curves with known contact says how far it can be trusted. Usage: python fit_real.py real.npz waves.npz OUT.npz [--curves 256] [--pop 128] [--gen 60]   (GPU)"""
import argparse, math, numpy as np, torch, lever_sim as s
w0, w1 = 60, 312

def fixed_for(i, per): return dict(wave=(i, i), amp=(.95, 1.05), w1=(2 * math.pi / per / 1.04, 2 * math.pi / per / .96), zs=[(8, 300), (4, 60), (2, 34)][i], q1=[(6, 60), (15, 200), (15, 200)][i])

def fit(Y, B, W, g, fixed, small, pop, gen):
    """Y (n, window) background-free curves. Returns residual (n, pop), labels (n, pop, 2), best curve, its parameters"""
    dv = Y.device; n = len(Y); clean = lambda v: v[:, w0:w1] - (v[:, w0:w1] @ B) @ B.T
    def cost(u):
        f = u.reshape(-1, s.DIM); x, z, ft, fr = s.run(s.draw(len(f), W, g, small=small, none=0., fixed=fixed, dev=str(dv), u=f), W); ok = fr & torch.isfinite(x).all(1) & (ft > 50) & (ft < 303); x = torch.nan_to_num(x, 0., 0., 0.).clamp(-1e3, 1e3); sm = s.labels(x, ft); r = ((clean(x).reshape(n, -1, w1 - w0) - Y[:, None]) ** 2).mean(-1).sqrt(); return torch.where(ok.reshape(n, -1), r, torch.inf), torch.stack([ft, sm], 1).reshape(n, -1, 2)
    u = torch.rand((n, pop * 4, s.DIM), generator=g, device=dv); c, l = cost(u); o = c.argsort(1)[:, :pop]; take = lambda v, o: v.gather(1, o.reshape(n, pop, *[1] * (v.dim() - 2)).expand(-1, -1, *v.shape[2:])); u, c, l = take(u, o), take(c, o), take(l, o); R = lambda *q: torch.rand(q, generator=g, device=dv)
    for k in range(gen):
        ix = lambda: (R(n, pop) * pop).long(); best = (R(n, pop) ** 2 * pop * .3).long(); o = c.argsort(1); b = take(u, o.gather(1, best)); v = u + .7 * (b - u) * (R(n, pop, 1) < .7) + (.3 + .5 * R(n, pop, 1)) * (take(u, ix()) - take(u, ix())) + .01 * torch.randn(u.shape, generator=g, device=dv); v = torch.where(R(n, pop, s.DIM) < .2 + .7 * R(n, pop, 1), v, u); v = (v % 2); v = torch.where(v > 1, 2 - v, v)
        cv, lv = cost(v); m = cv < c; u = torch.where(m[..., None], v, u); c = torch.where(m, cv, c); l = torch.where(m[..., None], lv, l)
    o = c.argsort(1); u = take(u, o); par = s.draw(n, W, g, small=small, none=0., fixed=fixed, dev=str(dv), u=u[:, 0]); return take(c, o), take(l, o), clean(s.run(par, W)[0]), par

def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('real'); A('waves'); A('out'); A('--curves', type=int, default=256); A('--pop', type=int, default=128); A('--gen', type=int, default=60); A('--chunk', type=int, default=64); a = ap.parse_args()
    R = np.load(a.real, allow_pickle=True); dv = 'cuda' if torch.cuda.is_available() else 'cpu'; g = torch.Generator(dv).manual_seed(5); W = torch.tensor(np.load(a.waves)['waves'], device=dv); keep = {}; pick = np.random.default_rng(1).permutation(2304)[:a.curves]
    for i in range(3):
        k = lambda q: R['%d_%s' % (i, q)]; P = torch.tensor(k('P'), device=dv); sh = 306 - int(P.argmin()); P = P.roll(sh); t = torch.arange(w0, w1, device=dv).float(); B = torch.linalg.qr(torch.stack([torch.ones_like(t), t / 100 - 2, P[w0:w1] / 100, torch.gradient(P)[0][w0:w1]], 1))[0]; fx = fixed_for(i, float(k('period'))); small = 0. if i == 0 else 1.; clean = lambda v: v[:, w0:w1] - (v[:, w0:w1] @ B) @ B.T
        soft = torch.tensor(k('slope')[pick] < (.65, .86, .75)[i], device=dv); X = [torch.tensor(k('x%d' % q)[pick], device=dv).roll(sh, 1) for q in (0, 1)]; sim = s.draw(3 * a.curves, W, g, small=small, none=0., fixed=fx, dev=dv); x, z, ft, fr = s.run(sim, W); ok = (fr & torch.isfinite(x).all(1) & (ft > 50) & (ft < 303)).nonzero()[:a.curves, 0]; x, ft = x[ok], ft[ok]; truth = torch.stack([ft, s.labels(x, ft)], 1); noise = float((torch.diff(X[0][:, 30:150], n=3).std(1) / 20 ** .5).median()); x = x + noise * torch.randn(x.shape, generator=g, device=dv); print(k('name'))
        for nm, v in (('known', x), ('scan0', X[0]), ('scan1', X[1])):
            Y = clean(v); out = [fit(Y[q:q + a.chunk], B, W, g, fx, small, a.pop, a.gen) for q in range(0, len(Y), a.chunk)]; c, l, bc, bp = [torch.cat(q) for q in zip(*out)]; keep.update({'%d_%s_curve' % (i, nm): Y.cpu().numpy(), '%d_%s_best' % (i, nm): bc.cpu().numpy(), '%d_%s_par' % (i, nm): bp.cpu().numpy()}); sz = Y.std(1); good = c <= c[:, :1] * 1.15 + noise * .2; pos = torch.stack([torch.where(good, l[..., j], torch.nan).nanmedian(1)[0] for j in (0, 1)], 1); spread = torch.stack([(torch.where(good, l[..., j], torch.nan) - pos[:, j:j + 1]).abs().nanmean(1) for j in (0, 1)], 1); keep.update({'%d_%s_pos' % (i, nm): pos.cpu().numpy() - sh, '%d_%s_spread' % (i, nm): spread.cpu().numpy(), '%d_%s_left' % (i, nm): (c[:, 0] / sz).cpu().numpy()})
            if nm == 'known': e = (pos - truth).abs(); print('  simulated, contact known, %d curves: left over %.1f %% of the signal; error touch %.1f samples (90 %% %.1f), minimum %.1f (%.1f)' % (len(Y), 100 * (c[:, 0] / sz).median(), *[float(e[:, j].quantile(q)) for j in (0, 1) for q in (.5, .9)]), flush=True)
            elif nm == 'scan0':
                for gn, q in (('soft', soft), ('stiff', ~soft)): print('  real %s, %d curves: left over %.2f nm = %.1f %% of the signal (90 %% %.1f), fast noise %.3f nm; touch %.0f, minimum %.0f, spread of the touch %.1f samples' % (gn, q.sum(), c[q, 0].median(), 100 * (c[:, 0] / sz)[q].median(), 100 * float((c[:, 0] / sz)[q].quantile(.9)), noise, pos[q, 0].median() - sh, pos[q, 1].median() - sh, spread[q, 0].median()), flush=True)
            else: d = (torch.tensor(keep['%d_scan0_pos' % i], device=dv) + sh - pos).abs(); print('  two scans differ by: touch %.1f samples (soft %.1f, stiff %.1f), minimum %.1f' % (d[:, 0].median(), d[soft, 0].median(), d[~soft, 0].median(), d[:, 1].median()), flush=True)
    np.savez_compressed(a.out, pick=pick, **keep)

if __name__ == '__main__': main()
