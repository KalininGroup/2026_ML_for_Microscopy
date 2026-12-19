"""Offline test of try1/skill.py on a fake microscope (synthetic powder, swapped / mirrored axes, stage scale error)."""
import importlib.util, math, sys, time, types
import numpy as np
from scipy import ndimage as ndi

SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try1", SK)
skill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skill)


class Mag:
    def __init__(self, nominal, calibrated):
        self.nominal, self.calibrated = nominal, calibrated


MAGS = [Mag(v, v * 0.98) for v in (8300, 11000, 14000, 17500, 21500, 28500, 36000, 46000, 59000, 74000, 94000, 120000, 20000, 50000, 15000, 7300)]


def make_world(seed, half=6000.0, dens=33e-6):
    rng = np.random.default_rng(seed)
    N = int(dens * (2 * half) ** 2)
    P = []
    for _ in range(N):
        dv = float(np.clip(np.exp(rng.normal(math.log(26), 0.55)), 4, 100))
        kind = rng.choice(["cube", "sphere", "rod"], p=[0.4, 0.33, 0.27])
        x, y = rng.uniform(-half, half, 2)
        th = rng.uniform(0, math.pi)
        if kind == "cube":
            a = dv / 1.2407
            P.append(dict(kind=kind, x=x, y=y, th=th, a=a, d=dv, asp=1.0, t=a))
        elif kind == "sphere":
            P.append(dict(kind=kind, x=x, y=y, th=th, a=dv, d=dv, asp=1.0, t=dv))
        else:
            w = dv / (1.5 * 5) ** (1 / 3)
            P.append(dict(kind=kind, x=x, y=y, th=th, a=w, L=5 * w, d=dv, asp=5.0, t=w))
    return P


class Fake:
    def __init__(self, world, Ptrue, scale, centre_offset=(50.0, -40.0), seed=0):
        self.world, self.Pt, self.scale = world, np.asarray(Ptrue, float), scale
        self.rng = np.random.default_rng(seed)
        self.off = np.array(centre_offset)
        self.cmd = np.array([800.0, -600.0])         # readback (nm)
        self.act = self.cmd.copy()                    # actual view centre relative to readback frame
        self.mag = MAGS[12]
        self.int = 0.457
        self.nimg = 0
        self.m = self
        self.optics = types.SimpleNamespace(
            magnification=types.SimpleNamespace(available_values=MAGS),
            intensity=0.457)
        self.optics_ref = self.optics
        self.optics.magnification.value = self.mag
        self.specimen = types.SimpleNamespace(stage=types.SimpleNamespace(
            absolute_move=self.absolute_move))
        self.acquisition = types.SimpleNamespace(acquire_camera_image=self.acquire)
        self.stage_pos = types.SimpleNamespace(x=self.cmd[0] * 1e-9, y=self.cmd[1] * 1e-9)
        self.specimen.stage.position = self.stage_pos
        self.start = self.cmd.copy()

    def absolute_move(self, sp):
        new = np.array([sp.x * 1e9, sp.y * 1e9])
        self.act = self.act + self.scale * (new - self.cmd) + self.rng.normal(0, 8.0, 2)
        self.cmd = new
        self.stage_pos.x, self.stage_pos.y = sp.x, sp.y

    def acquire(self, cam, n, exp):
        self.nimg += 1
        if n == 1024:
            self.log = getattr(self, "log", [])
            self.log.append(self.act.copy())
        mag = self.optics.magnification.value
        px1024 = 58720.0 / mag.calibrated
        px = px1024 * 1024.0 / n
        I = float(self.optics.intensity)
        base = 8290.0 * (px / 2.936) ** 2 * exp * (14.0 if I <= 0.55 else 14.0 ** (1 - (I - 0.55) / 0.2) if I < 0.75 else 1.0)
        idx = (np.arange(n) - (n - 1) / 2.0)
        img = np.ones((n, n))
        centre = self.act + self.off
        reach = 0.5 * n * px * 1.5 + 200
        for p in self.world:
            if abs(p["x"] - centre[0]) > reach or abs(p["y"] - centre[1]) > reach:
                continue
            ext = (p.get("L", p["a"] if p["kind"] != "sphere" else p["d"]) * 0.9 + 6)
            r_rel = np.array([p["x"], p["y"]]) - centre
            q = -(self.Pt @ r_rel) / px            # (row, col) of the particle centre
            cr, cc = q + (n - 1) / 2.0
            wpx = int(ext / px) + 3
            r0, r1 = int(max(0, cr - wpx)), int(min(n, cr + wpx + 1))
            c0, c1 = int(max(0, cc - wpx)), int(min(n, cc + wpx + 1))
            if r0 >= r1 or c0 >= c1:
                continue
            rr, cc_ = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
            qq = np.stack([rr - (n - 1) / 2.0, cc_ - (n - 1) / 2.0], -1)
            # world offset of each pixel from the view centre: r = -px Pt^T q
            rw = -px * (qq @ self.Pt)
            u = rw - r_rel
            ct, st = math.cos(p["th"]), math.sin(p["th"])
            ux, uy = u[..., 0] * ct + u[..., 1] * st, -u[..., 0] * st + u[..., 1] * ct
            if p["kind"] == "cube":
                mk = (abs(ux) < p["a"] / 2) & (abs(uy) < p["a"] / 2)
            elif p["kind"] == "sphere":
                mk = ux ** 2 + uy ** 2 < (p["d"] / 2) ** 2
            else:
                mk = (abs(ux) < p["L"] / 2) & (abs(uy) < p["a"] / 2)
            c = min(0.2, p["t"] / 100.0)
            img[r0:r1, c0:c1] *= 1 - c * mk
        # film edge arcs: a smooth ramp feature for registration texture
        img = ndi.gaussian_filter(img, 0.7)
        lit = np.ones((n, n))
        if I < 0.55:
            R = 600.0 + (I - 0.457) * 1e4
            yy, xx = np.meshgrid(idx, idx, indexing="ij")
            lit = (np.hypot(yy, xx) * px < R).astype(float)
        data = self.rng.poisson(np.maximum(img * lit * base, 0)).astype(float)
        out = types.SimpleNamespace(data=data, metadata=types.SimpleNamespace(binary_result=types.SimpleNamespace(
            pixel_size=types.SimpleNamespace(x=px * 1e-9, y=px * 1e-9))))
        return out


def truth(world, fake, size, aspect):
    c = fake.start + fake.off - fake.start     # true start view centre in the readback frame: readback0 + off? (frame handled below)
    return None


def run_case(seed, size, aspect, Ptrue, scale):
    world = make_world(seed)
    fk = Fake(world, Ptrue, scale, seed=seed)
    # the start view centre (true) = readback + off; skill frame = readback frame at start
    t0 = time.time()
    # the world coordinate system: true centre = act + off; act starts at the start readback
    out = skill.run(fk, size_nm=size, aspect=aspect)
    dt = time.time() - t0
    start_true = fk.start + fk.off
    # truth in the skill frame: world - off
    sel = [p for p in world if abs(p["x"] - start_true[0]) <= 3000 and abs(p["y"] - start_true[1]) <= 3000
           and size[0] <= p["d"] <= size[1] and aspect[0] <= p["asp"] <= aspect[1]]
    found = out["positions_nm"]
    used, tp = set(), 0
    for (x, y) in found:
        for i, p in enumerate(sel):
            if i not in used and math.hypot(p["x"] - fk.off[0] - x, p["y"] - fk.off[1] - y) <= 0.5 * p["d"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(found) if found else 0.0
    rec = tp / len(sel) if sel else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    # diagnostic: size-estimate bias against the nearest true particle of any size
    allp = [p for p in world if abs(p["x"] - start_true[0]) <= 3100 and abs(p["y"] - start_true[1]) <= 3100]
    tx = np.array([[p["x"] - fk.off[0], p["y"] - fk.off[1]] for p in allp])
    rat = {"cube": [], "sphere": [], "rod": []}
    nomatch = 0
    for j, (x, y) in enumerate(found):
        dd = np.hypot(tx[:, 0] - x, tx[:, 1] - y)
        i = int(np.argmin(dd))
        if dd[i] < 0.5 * allp[i]["d"] + 5:
            rat[allp[i]["kind"]].append(out["diameters_nm"][j] / allp[i]["d"])
        else:
            nomatch += 1
    print("   found without any true particle nearby:", nomatch, " d_est/d_true median by kind:",
          {k: (round(float(np.median(v)), 2), len(v)) for k, v in rat.items() if v})
    if "tile_shifts_px" in out:
        px_ = out["px_nm"]
        # image log: [tile0 (exposure test img excluded since n==1024 only), cal x, cal y, then flood order]; the first
        # 1024 image is tile 0
        L = fk.log
        d_true = [np.asarray(Ptrue, float) @ (l - L[0]) / px_ for l in L]
        err = [float(np.hypot(*(np.array(a) - b))) for a, b in zip(out["tile_shifts_px"], d_true)]
        print("   tile shift errors (px):", np.round(err, 1).tolist())
    keep = {k: v for k, v in out.items() if k not in ("positions_nm", "diameters_nm", "aspects", "tile_shifts_px")}
    print("seed %d size %s asp %s P %s scale %.2f -> true %d found %d tp %d prec %.2f rec %.2f F1 %.2f  images %d  %.1fs" % (
        seed, size, aspect, np.asarray(Ptrue).tolist(), scale, len(sel), len(found), tp, prec, rec, f1, fk.nimg, dt))
    print("   ", keep)
    return f1


if __name__ == "__main__":
    which = sys.argv[1]
    cases = {
        "a": (1, (20.0, 60.0), (1.0, 1.6), [[0, 1], [1, 0]], 0.85),
        "b": (2, (40.0, 120.0), (1.0, 1.6), [[0, -1], [1, 0]], 0.9),
        "c": (3, (10.0, 30.0), (1.0, 1.6), [[0, 1], [1, 0]], 0.8),
        "d": (4, (20.0, 60.0), (3.0, 50.0), [[1, 0], [0, -1]], 1.0),
    }
    run_case(*cases[which])
