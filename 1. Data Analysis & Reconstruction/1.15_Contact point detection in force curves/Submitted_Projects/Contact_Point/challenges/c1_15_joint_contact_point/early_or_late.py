"""On the soft places at 18 kHz the force grows gently before the steep rise. Is that already contact? The moving-lever simulator is fitted twice to the same real curves: free, and with the first touch
forbidden before the last low point that precedes the steep rise. The second fit may still use every force at a distance that the simulator has (attraction, air damping), so only contact is tested:
if the gentle part is contact, the second fit must be worse. Usage: python early_or_late.py real.npz waves.npz [--curves 96] [--gen 250]   (GPU, prints only)"""
import argparse, numpy as np, torch, lever_sim as s, fit_real as f
from scipy.ndimage import uniform_filter1d

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('real'); A('waves'); A('--curves', type=int, default=96); A('--gen', type=int, default=250); a = ap.parse_args(); R = np.load(a.real, allow_pickle=True); dv = 'cuda'; W = torch.tensor(np.load(a.waves)['waves'], device=dv); run = s.run
    for i in (2, 1, 0):
        k = lambda q: R['%d_%s' % (i, q)]; soft = np.where(k('slope') < (.65, .86, .75)[i])[0]; pick = np.random.default_rng(2).choice(soft, a.curves, replace=False); P = torch.tensor(k('P'), device=dv); sh = 306 - int(P.argmin()); P = P.roll(sh); t = torch.arange(f.w0, f.w1, device=dv).float(); B = torch.linalg.qr(torch.stack([torch.ones_like(t), t / 100 - 2, P[f.w0:f.w1] / 100, torch.gradient(P)[0][f.w0:f.w1]], 1))[0]
        X = torch.tensor(k('x0')[pick], device=dv).roll(sh, 1)[:, f.w0:f.w1]; Y = X - (X @ B) @ B.T; y = uniform_filter1d(Y.cpu().numpy(), 5, axis=1); peak = y[:, 170:].argmax(1) + 170; last = np.empty(a.curves)
        for j in range(a.curves):          # last local minimum before the main rise
            v = y[j, :peak[j]]; m = np.where((v[1:-1] <= v[:-2]) & (v[1:-1] < v[2:]) & (v[1:-1] < np.median(y[j]) ))[0] + 1; last[j] = (m[-1] if len(m) else v.argmin()) + f.w0
        left = {}
        for name, lim in (('free', None), ('late', torch.tensor(last - 3, device=dv))):
            g = torch.Generator(dv).manual_seed(5)
            if lim is None: s.run = run
            else:
                def late(par, waves, lim=lim): x, z, ft, fr = run(par, waves); n = len(lim); q = lim.repeat_interleave(len(ft) // n) if len(ft) % n == 0 else None; return x, z, torch.where(ft >= q, ft, -1.) if len(ft) > n else ft, fr
                s.run = late
            c, l, b, p = f.fit(Y, B, W, g, f.fixed_for(i, float(k('period'))), 0. if i == 0 else 1., 128, a.gen); left[name] = (c[:, 0] / Y.std(1)).cpu().numpy(); left[name + '_t'] = l[:, 0, 0].cpu().numpy()
        r = left['late'] / left['free']; print('%s, %d soft curves: last low point at %.0f; free fit: touch at %.0f, %.1f %% of the signal left over; touch not before the last low point: %.1f %%; ratio %.2f (10-90 %%: %.2f-%.2f), free fit better in %.0f %%' % (k('name'), a.curves, np.median(last), np.median(left['free_t']), 100 * np.median(left['free']), 100 * np.median(left['late']), np.median(r), *np.percentile(r, [10, 90]), 100 * (r > 1).mean()), flush=True)
