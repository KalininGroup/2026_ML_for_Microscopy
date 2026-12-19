import sys
import numpy as np
sys.path.insert(0, "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/")
import l5_off as O
O.want = O.want & (np.abs(O.T[:, 0] - O.x0) <= 3000) & (np.abs(O.T[:, 1] - O.y0) <= 3000)
keep = O.pipeline()
cls = O.classify(keep)
print("try2 rule", len(keep), tuple(round(v, 3) for v in O.f1(keep, cls)))
lo = O.lo
for f in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
    sel = [k for k in keep if k[2] >= f * lo]
    cl = O.classify(sel)
    print("deq >= %.1f x lo" % f, len(sel), tuple(round(v, 3) for v in O.f1(sel, cl)))
# aspect cut: needle elongation measured
for a in (2.4, 3.0, 3.5, 4.0, 4.5):
    sel = [k for k in keep if k[3] >= a and k[2] >= 1.0 * lo]
    cl = O.classify(sel)
    print("asp >= %.1f and deq>=lo" % a, len(sel), tuple(round(v, 3) for v in O.f1(sel, cl)))
