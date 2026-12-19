"""What the simulator leaves unexplained on real curves (fit_real.py), in units of the size of each signal, faded out at both ends: added to the training curves as a disturbance.
Kept as 40 principal shapes (93 % of the variance), 50 kB. Usage: python leftover.py fit.npz leftover.npz"""
import sys, numpy as np


def load(path): d = np.load(path); z = np.zeros((len(d['c']), 612), np.float32); z[:, 60:312] = (d['c'] * d['a']) @ (d['v'] * d['b'][:, None]); return z


if __name__ == '__main__':
    K = np.load(sys.argv[1]); out = []; f = np.ones(252); f[:15] = np.linspace(0, 1, 15); f[-8:] = np.linspace(1, 0, 8); k = 40
    for i in range(3):
        for q in ('scan0', 'scan1'): y = K['%d_%s_curve' % (i, q)]; r = (y - K['%d_%s_best' % (i, q)]) / y.std(1, keepdims=True); out.append((r * f)[np.abs(r).max(1) < 3]); print(i, q, len(out[-1]), 'rms, share of the signal', np.percentile(r.std(1), [10, 50, 90]).round(3))
    U, s, V = np.linalg.svd(np.concatenate(out).astype(np.float32), full_matrices=False); C = U[:, :k] * s[:k]; a = np.abs(C).max(0) / 127; b = np.abs(V[:k]).max(1) / 127; print('variance kept %.3f' % ((s[:k] ** 2).sum() / (s ** 2).sum()))
    np.savez_compressed(sys.argv[2], c=np.round(C / a).astype(np.int8), v=np.round(V[:k] / b[:, None]).astype(np.int8), a=a.astype(np.float32), b=b.astype(np.float32), pick=K['pick'])
