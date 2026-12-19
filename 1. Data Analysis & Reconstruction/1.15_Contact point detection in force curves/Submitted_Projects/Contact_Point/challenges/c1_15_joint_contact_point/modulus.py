"""What the error of the contact point does to the elastic modulus, from the saved errors of cross_test.py, no new run. Sphere: modulus ~ 1 / depth^1.5, so a first touch found too late makes the sample look
stiffer. Only soft curves (below 300 MPa) pressed at least 3 nm deep; a found depth below 1 nm counts as 1 nm. A relative number: nothing here is an absolute modulus. Usage: python modulus.py cross_final.npz"""
import sys, numpy as np
R = np.load(sys.argv[1])
for name in [k[:-5] for k in R.files if k.endswith('|soft')]:
    E, depth = R[name + '|soft']; q = (E < .3) & (depth > 3); print('\n%s: %d soft curves, depth %.0f nm (median)' % (name, q.sum(), np.median(depth[q])))
    for k in [k for k in R.files if k.startswith(name + '|ft|')]: e = R[k][1][q]; r = 100 * ((depth[q] / np.maximum(depth[q] + e, 1)) ** 1.5 - 1); print('    %-30s modulus off by %5.1f %% (median size), %3.0f %% of the curves off by more than 20 %%, bias %+.1f %%' % (k.split('|')[2], np.median(np.abs(r)), 100 * (np.abs(r) > 20).mean(), np.median(r)))
