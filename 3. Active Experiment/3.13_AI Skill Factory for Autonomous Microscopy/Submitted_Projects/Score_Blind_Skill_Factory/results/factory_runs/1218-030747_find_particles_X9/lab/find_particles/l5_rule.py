import sys, math
import numpy as np
from scipy import ndimage as ndi
from skimage import measure
sys.argv = [sys.argv[0]] + sys.argv[1:]
import importlib
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
sys.path.insert(0, LAB)
import l5_off as O

mod = O.mod


def make_rule(fc, fe, el_c=2.5, use_axis=True):
    def rule(dets, fl, px, hi):
        r, valid = fl
        n = r.shape[0]
        hp = ndi.gaussian_filter(r, mod.EDGE_BAND_NM[0] / px) - ndi.gaussian_filter(r, mod.EDGE_BAND_NM[1] / px)
        se = max(1.5, 0.12 * hi / px)
        es = ndi.gaussian_filter(hp * hp, se)
        med = float(np.median(es[valid]))
        mad = 1.4826 * float(np.median(np.abs(es[valid] - med))) + 1e-12
        mask = ((es - med) / mad > mod.EDGE_Z) & valid
        mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=2))
        lab = measure.label(mask, connectivity=2)
        info = {}
        for p in measure.regionprops(lab):
            el = p.axis_major_length / max(p.axis_minor_length, 1e-6)
            dq = 2.0 * math.sqrt(p.area * px * px / math.pi)
            ext = p.axis_major_length / 1.1547 * px
            info[p.label] = (el, dq, ext)
        keep = []
        for f in dets:
            length = f[2] * (f[3] ** 2 / 1.5) ** (1.0 / 3.0)
            ix, iy = int(round(f[0])), int(round(f[1]))
            l_ = lab[iy, ix] if 0 <= iy < n and 0 <= ix < n else 0
            drop = False
            if l_ > 0:
                el, dq, ext = info[l_]
                if el <= el_c:
                    drop = dq > fc * length
                else:
                    drop = (ext if use_axis else dq) > fe * length
            if not drop:
                keep.append(f)
        return keep, len(dets) - len(keep)
    return rule


if __name__ == "__main__":
    want_win = (np.abs(O.T[:, 0] - O.x0) <= 3000) & (np.abs(O.T[:, 1] - O.y0) <= 3000)
    O.want = O.want & want_win
    print("wanted in window", int(O.want.sum()))
    configs = [(float(sys.argv[3]), float(sys.argv[4]))]
    for fc, fe in configs:
        mod._drop_needles_in_big_objects = make_rule(fc, fe)
        k = O.pipeline()
        cl = O.classify(k)
        print("fc", fc, "fe", fe, "returned", len(k), "m,P,R,F1", tuple(round(v, 3) for v in O.f1(k, cl)))
