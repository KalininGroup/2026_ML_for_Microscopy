import importlib.util, types
import numpy as np
spec = importlib.util.spec_from_file_location("skill", "results/factory_runs/1218-010504_find_particles/loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rng = np.random.default_rng(1)
N = 3000
canvas = np.ones((N, N))
for _ in range(900):
    r, c = rng.integers(60, N - 60, 2); s = rng.integers(3, 9)
    canvas[r:r + s, c:c + s] = 0.8
yy, xx = np.mgrid[0:N, 0:N]


class Pos: pass
state = {"x": 0.0, "y": 0.0, "calls": 0, "int": 0.457}


class Stage:
    @property
    def position(self):
        p = Pos(); p.x = state["x"] * 1e-9; p.y = state["y"] * 1e-9; return p

    def absolute_move(self, sp):
        state["x"] = sp.x * 1e9; state["y"] = sp.y * 1e9


class Optics:
    @property
    def intensity(self): return state["int"]

    @intensity.setter
    def intensity(self, v): state["int"] = v


class Acq:
    def acquire_camera_image(self, cam, n, t):
        state["calls"] += 1
        px = 3006.5 / n
        # content shift per stage nm (image col,row): stage x -> (0.09, 0.8), stage y -> (0.8, -0.09)
        cx = N / 2 - (0.09 * state["x"] + 0.8 * state["y"]) / 5.87
        cy = N / 2 - (0.8 * state["x"] - 0.09 * state["y"]) / 5.87
        f = 512.0 / n
        rr = (np.arange(n) - n / 2) * f + cy
        cc = (np.arange(n) - n / 2) * f + cx
        img = canvas[np.clip(rr.astype(int), 0, N - 1)][:, np.clip(cc.astype(int), 0, N - 1)]
        d = types.SimpleNamespace()
        gain = min(1.0, max(0.0, (state["int"] - 0.45) / 0.1))
        yv, xv = np.mgrid[0:n, 0:n]
        rad = np.hypot(yv - n / 2, xv - n / 2) / (n / 2)
        illum = np.where(rad < 0.3 + 3 * gain, 1.0, 0.0) if gain < 1 else np.ones((n, n))
        d.data = (3e4 * (t / 0.5) * img * illum * (512.0 / n) ** 0 + rng.normal(0, 150, (n, n)))
        d.metadata = types.SimpleNamespace(binary_result=types.SimpleNamespace(pixel_size=types.SimpleNamespace(x=px * 1e-9)))
        return d


m = types.SimpleNamespace(specimen=types.SimpleNamespace(stage=Stage()), optics=Optics(), acquisition=Acq())
# force one failed registration to exercise the retake path
orig = mod._shift
cnt = {"n": 0}


def flaky(*a, **k):
    cnt["n"] += 1
    return None if cnt["n"] in (8, 9, 10, 11) else orig(*a, **k)


mod._shift = flaky
out = mod.run(m, size_nm=[20.0, 60.0], aspect=[1.0, 1.6])
print({k: v for k, v in out.items() if k not in ("candidates", "positions_nm")})
print("n positions", len(out["positions_nm"]), "calls", state["calls"], "final stage", state["x"], state["y"], "int", state["int"])
