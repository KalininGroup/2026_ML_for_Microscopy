import sys, json, numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
sk = bench()
seed = 55
P = np.load(LAB + "lastP.npy"); D = np.load(LAB + "lastD.npy")
px = 2.936
t = np.radians(264.0)
R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
M = P @ R
c = 512 - M[:, 0] / px; r = 512 + M[:, 1] / px
ok = (c > 8) & (c < 1016) & (r > 8) & (r < 1016)


def depth(d):
    g = ndi.gaussian_filter(d, 1.5) / ndi.gaussian_filter(d, 40)
    noise = 1.4826 * np.median(np.abs(g - np.median(g)))
    dep = np.zeros(len(P))
    for i in np.nonzero(ok)[0]:
        r0, c0 = int(r[i]), int(c[i])
        dep[i] = 1 - g[r0 - 3:r0 + 4, c0 - 3:c0 + 4].min()
    out = []
    for lo, hi in ((0, 10), (10, 15), (15, 20), (20, 30), (30, 60)):
        s = ok & (D >= lo) & (D < hi)
        out.append((lo, hi, int(s.sum()), round(float(np.median(dep[s]) / noise), 2), round(float(np.mean(dep[s] / noise > 4)), 2)))
    return noise, out


with twin(slot=23) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    i0 = m.optics.intensity
    for f, n, t_ in ((0.7, 1024, 1.0), (0.7, 1024, 4.0), (0.85, 1024, 1.0), (0.78, 1024, 1.0)):
        m.optics.intensity = i0 * f
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t_)
        d = np.array(img.data, float)
        print("f", f, "t", t_, "mean", d.mean(), "max", d.max(), "min", d.min())
        print(depth(d))
        np.save(LAB + "e3_%.2f_%.0f.npy" % (f, t_), d)
    m.optics.intensity = i0
