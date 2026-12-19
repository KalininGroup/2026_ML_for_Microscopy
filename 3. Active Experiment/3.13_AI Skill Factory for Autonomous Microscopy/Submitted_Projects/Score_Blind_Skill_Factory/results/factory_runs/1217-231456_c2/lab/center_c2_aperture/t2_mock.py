"""try2 モック: 装置の簡易モデルでスキルの論理（欠け・縮め・Newton）を確かめる（ツインは使わない）。"""
import sys, importlib.util, types
import numpy as np

spec = importlib.util.spec_from_file_location("sk", sys.argv[1])
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
G0 = np.array([1.64e-6, -1.17e-6])
M_TRUE = np.array([[0.35, 0.02], [-0.01, -0.35]])
IC = 0.457138 + 0.025


class Fake:
    def __init__(self, a0, astar, g0=G0, rscale=1700.0, shift=(0.3e-6, -0.2e-6)):
        self.astar = np.array(astar); self.g0 = g0; self.rscale = rscale; self.shift = np.array(shift)
        self.intensity = 0.457138
        mags = [types.SimpleNamespace(nominal=n) for n in (20000, 5000, 1000)]
        self.optics = types.SimpleNamespace(
            intensity=0.457138, magnification=types.SimpleNamespace(value=mags[0], available_values=mags),
            aperture_mechanisms=types.SimpleNamespace(C2=types.SimpleNamespace(position=types.SimpleNamespace(x=a0[0], y=a0[1]))))
        self.acquisition = types.SimpleNamespace(acquire_camera_image=self.acq)
        self.nacq = 0

    def acq(self, cam, size, exposure):
        self.nacq += 1
        I = self.optics.intensity
        p = self.optics.aperture_mechanisms.C2.position
        a = np.array([p.x, p.y])
        g = self.g0 + M_TRUE @ (a - self.astar)
        c = (I - IC) * g + self.shift                  # m
        px = 15.8e-9 * 512 / size
        r = self.rscale * abs(I - IC) * size / 512
        yy, xx = np.mgrid[0:size, 0:size]
        cx = size / 2 + c[0] / px; cy = size / 2 + c[1] / px
        d = ((xx - cx) ** 2 + (yy - cy) ** 2 < r * r) * 100.0 + 1.0
        d = d + np.random.default_rng(self.nacq).normal(0, 2.0, d.shape)
        md = types.SimpleNamespace(binary_result=types.SimpleNamespace(pixel_size=types.SimpleNamespace(x=px)))
        return types.SimpleNamespace(data=d, metadata=md)


def metric_um(f):
    p = f.optics.aperture_mechanisms.C2.position
    return np.linalg.norm(np.array([p.x, p.y]) - f.astar) * 1e6


import autoscript_tem_microscope_client.structures as st
for name, off, size in [("far16", (16e-6, -7e-6), 512), ("near2.4", (2.2e-6, 1.0e-6), 512), ("very far 30", (-25e-6, 17e-6), 512),
                        ("far16 @256", (16e-6, -7e-6), 256), ("near0.05", (0.03e-6, 0.02e-6), 512),
                        ("clip far16", (16e-6, -7e-6), 512), ("clip near", (2.2e-6, 1.0e-6), 256)]:
    astar = np.array([5e-6, -3e-6])
    f = Fake(astar + np.array(off), astar, rscale=3300.0 if "clip" in name else 1700.0)
    res = sk.run(f, size=size)
    print(name, "start %.2f µm -> end %.3f µm (metric ~%.4f)" % (np.linalg.norm(off) * 1e6, metric_um(f), 0.05 * metric_um(f)), res)
    assert f.optics.intensity == 0.457138
