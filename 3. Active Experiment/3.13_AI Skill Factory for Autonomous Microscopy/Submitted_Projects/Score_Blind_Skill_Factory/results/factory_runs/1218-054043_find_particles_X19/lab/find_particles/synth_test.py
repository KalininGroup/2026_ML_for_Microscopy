"""Offline test (no twin): synthetic 3x3 spiral of tiles with per-move gains, one y step with a lateral error, and
(optionally) one corrupted link. Checks _consensus_dir, the link rejection and the recovered axis rotation."""
import importlib.util, math, sys
import numpy as np

def load(path):
    spec = importlib.util.spec_from_file_location("skx", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

NEW = load("results/factory_runs/1218-054043_find_particles_X19/loop1/find_particles/try1/skill.py")
OLD = load("results/factory_runs/1218-054043_find_particles_X19/loop1/find_particles/try0/skill.py")

rng = np.random.default_rng(5)
C = 1300
canvas = rng.normal(0, 0.012, (C, C))
yy, xx = np.mgrid[0:C, 0:C]
for _ in range(2600):
    r0, c0 = rng.uniform(20, C - 20, 2); rad = rng.uniform(2.0, 5.0)
    canvas -= 0.06 * np.exp(-(((yy - r0) ** 2 + (xx - c0) ** 2) / (2 * (rad / 1.6) ** 2))) * (np.abs(yy - r0) < 20) * (np.abs(xx - c0) < 20)
n = 256
theta = math.radians(6.2)
ux = np.array([math.cos(theta), math.sin(theta)])
uy = np.array([-math.sin(theta), math.cos(theta)])
step_px = 0.72 * n
grid = NEW._spiral(1)
gains = [0.80, 0.75, 0.9, 0.85, 0.7, 0.9, 0.8, 0.95]


def build(lateral_deg, bad_link=None):
    pos = np.array([C / 2 - n / 2, C / 2 - n / 2], float)
    origins = [pos.copy()]
    for k in range(1, 9):
        di = grid[k][0] - grid[k - 1][0]; dj = grid[k][1] - grid[k - 1][1]
        u = ux * di if di else uy * dj
        if k == 5 and lateral_deg:                      # one y step with a lateral error
            a = math.radians(lateral_deg)
            u = np.array([math.cos(a) * u[0] - math.sin(a) * u[1], math.sin(a) * u[0] + math.cos(a) * u[1]])
        pos = pos + gains[k - 1] * step_px * u
        origins.append(pos.copy())
    tiles = []
    for k, (ij, o) in enumerate(zip(grid, origins)):
        r, c = int(round(o[0])), int(round(o[1]))
        tiles.append(dict(ij=ij, x=canvas[r:r + n, c:c + n].copy()))
    return tiles


px = 2.936e-9
for lat in (0.0, 3.0):
    for mod, name in ((OLD, "old"), (NEW, "new")):
        orig = mod._shift
        if bad_link := (lat == 3.0):
            cnt = [0]
            def shaky(a, b, fa=None, fb=None, _o=orig, _c=cnt):
                s, pk, ncc = _o(a, b, fa, fb)
                _c[0] += 1
                if _c[0] == 12:                          # corrupt one link by (7, -6) px, keep it "reliable"
                    s = s + np.array([7.0, -6.0])
                return s, pk, ncc
            mod._shift = shaky
        res = mod._analyse(build(lat), px, n, 0.0, 0.0, [10.0, 30.0], [1.0, 1.6], step_px * px * 1e9)
        mod._shift = orig
        print("lateral %.1f deg  %s: rot %.3f (true 6.200)  links %s  rejected %s  scatter %s  notes %s" % (
            lat, name, res.get("axes_rotation_deg", float("nan")), res.get("links"), res.get("links_rejected"),
            res.get("axes_step_scatter_deg"), res.get("notes")))

# unit test of the consensus direction
d, sp = NEW._consensus_dir([np.array([1.0, 0.1]), np.array([1.0, 0.11]), np.array([1.0, 0.09]), np.array([1.0, 0.5])])
print("consensus", np.degrees(math.atan2(d[1], d[0])), "expected ~", math.degrees(math.atan2(0.1, 1.0)), "range", sp)
