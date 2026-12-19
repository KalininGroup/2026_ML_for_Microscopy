"""Does predict.py work here? Makes 300 simulated curves with a known contact (the laws of unseen_sim.py, a lever like WM0.8PTD at 10 kHz, a plain cosine as free wave: nothing from a real file) and afterwards
compares the answer with the truth. Usage: python example.py make example_in.npz;  python predict.py --method joint --curves example_in.npz --out example_out.npz;  python example.py check example_in.npz example_out.npz"""
import sys, numpy as np

if sys.argv[1] == 'make':
    import unseen_sim as u
    w = (115 * (1 + np.cos(2 * np.pi * np.arange(u.N * u.SUB) / u.N / u.SUB))).astype(np.float32); S = u.curves(1500, [dict(wave=w, k=.99, period=23.3, q=(30, 130), D=(5, 60), noise=.02, pull=3., peak=10.4)], 4); n = min(300, len(S['x']))
    np.savez(sys.argv[2], x=S['x'][:n], P=w[::u.SUB], k=.99, period=23.3, true_touch=S['ft'][:n], true_height=S['true'][:n]); print(n, 'curves with a known contact written to', sys.argv[2])
else:
    I, O = np.load(sys.argv[2]), np.load(sys.argv[3]); t, T = O['first_touch'], I['true_touch']; a = np.arange(len(T)); z = I['true_height']; at = lambda v: (lambda q: z[a, q] + (v - q) * (z[a, q + 1] - z[a, q]))(np.clip(v, 0, 610).astype(int)); e = np.abs(at(t) - at(T))
    print('first touch against the truth: median %.2f nm (%.2f samples), 90 %% below %.2f nm; refused %.0f %%' % (np.median(e), np.median(np.abs(t - T)), np.percentile(e, 90), 100 * O['refused'].mean()))
