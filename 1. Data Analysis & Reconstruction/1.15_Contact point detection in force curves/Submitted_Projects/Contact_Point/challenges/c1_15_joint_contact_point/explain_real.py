"""Does the training simulator contain curves like the real ones? For every real curve the closest of many simulated curves of the SAME lever is found (after removing offset, tilt and a part linear in the
height from both, samples 60-312), and what is left over is compared with the fast noise of the curve. The contact of the 30 closest curves is an answer that uses no network.
Usage: python explain_real.py real.npz waves.npz OUT.npz [--n 3000000]   (GPU)"""
import argparse, math, numpy as np, torch, lever_sim as s

def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('real'); A('waves'); A('out'); A('--n', type=int, default=3000000); A('--chunk', type=int, default=250000); a = ap.parse_args(); R = np.load(a.real, allow_pickle=True); dv = 'cuda' if torch.cuda.is_available() else 'cpu'; g = torch.Generator(dv).manual_seed(77); W = torch.tensor(np.load(a.waves)['waves'], device=dv); keep = {}; w0, w1 = 60, 312
    for i in range(3):
        k = lambda q: R['%d_%s' % (i, q)]; P = torch.tensor(k('P'), device=dv); sh = 306 - int(P.argmin()); P = P.roll(sh); X = torch.tensor(k('x0'), device=dv).roll(sh, 1); per = float(k('period')); slow = i == 0; t = torch.arange(w0, w1, device=dv).float(); dP = torch.gradient(P)[0]
        B = torch.linalg.qr(torch.stack([torch.ones_like(t), t / 100 - 2, P[w0:w1] / 100, dP[w0:w1]], 1))[0]; clean = lambda v: v[:, w0:w1] - (v[:, w0:w1] @ B) @ B.T; Y = clean(X); noise = torch.diff(X[:, 30:150], n=3).std(1) / 20 ** .5; n = len(Y); K = 30; best = torch.full((n, K), torch.inf, device=dv); lab = torch.zeros(n, K, 2, device=dv); m = a.chunk; fitc = torch.zeros(n, w1 - w0, device=dv)
        fixed = dict(wave=(i, i), amp=(.97, 1.03), w1=(2 * math.pi / per / 1.03, 2 * math.pi / per / .97), zs=(8, 300) if slow else (4, 60) if i == 1 else (2, 34), q1=(8, 60) if slow else (20, 200))
        for b in range(a.n // m):
            par = s.draw(m, W, g, small=0. if slow else 1., none=0., fixed=fixed, dev=dv); x, z, ft, fr = s.run(par, W); ok = fr & torch.isfinite(x).all(1) & (ft > 60) & (ft < 303); x, ft = x[ok], ft[ok]; sm = s.labels(x, ft); C = clean(x); c2 = (C * C).mean(1)
            for q in range(0, n, 256): d = c2[None] - 2 * (Y[q:q + 256] @ C.T) / C.shape[1] + (Y[q:q + 256] ** 2).mean(1, keepdim=True); v, j = d.topk(K, 1, largest=False); v = torch.cat([best[q:q + 256], v], 1); u = torch.cat([lab[q:q + 256], torch.stack([ft[j], sm[j]], 2)], 1); better = (d.amin(1) < best[q:q + 256, 0])[:, None]; fitc[q:q + 256] = torch.where(better, C[j[:, 0]], fitc[q:q + 256]); v, o = v.topk(K, 1, largest=False); best[q:q + 256] = v; lab[q:q + 256] = u.gather(1, o[..., None].expand(-1, -1, 2))
        r = best.clamp(min=0).sqrt(); sz = Y.std(1); soft = torch.tensor(k('slope') < (.65, .86, .75)[i], device=dv); med = lambda v: float(v.median()); L = lab.median(1)[0] - sh; print('%s' % k('name'))
        for nm, q in (('soft', soft), ('stiff', ~soft)): print('  %s, %d curves: left over by the closest curve %.2f nm (90 %% %.2f), fast noise %.3f, size of the signal %.1f nm: %.1f %% of it; touch %.0f, minimum %.0f, spread of the touch among the 30 closest %.1f samples' % (nm, q.sum(), med(r[q, 0]), float(r[q, 0].quantile(.9)), med(noise[q]), med(sz[q]), 100 * med(r[q, 0] / sz[q]), med(L[q, 0]), med(L[q, 1]), med(lab[q, :, 0].std(1))), flush=True)
        keep.update({'%d_left' % i: r.cpu().numpy(), '%d_touch' % i: lab[..., 0].cpu().numpy() - sh, '%d_min' % i: lab[..., 1].cpu().numpy() - sh, '%d_size' % i: sz.cpu().numpy(), '%d_real' % i: Y.cpu().numpy(), '%d_best' % i: fitc.cpu().numpy()})
    np.savez_compressed(a.out, **keep)

if __name__ == '__main__': main()
