import importlib.util, sys
import numpy as np
import warnings
warnings.filterwarnings("ignore")
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
SKILL = "results/factory_runs/1218-030747_find_particles_X9/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
px = 2.936
regs = {k: mod._prep_reg(np.load(LAB + "tile_s51_1024_%s.npy" % k), px) for k in "cen"}
print("r stats", regs["c"]["r"].std(), np.abs(regs["c"]["r"]).max(), regs["c"]["px"], regs["c"]["n"])


def ncc_map(new, prev):
    n = new["n"]; P = 2 * n
    a, b, ma, mb = new["r"], prev["r"], new["m"], prev["m"]
    F = lambda x: np.fft.rfft2(x, s=(P, P))
    I = lambda x: np.fft.irfft2(x, s=(P, P))
    cc = I(F(a) * np.conj(F(b)))
    nn = I(F(ma) * np.conj(F(mb)))
    ea = I(F(a * a) * np.conj(F(mb)))
    eb = I(F(ma) * np.conj(F(b * b)))
    ncc = cc / np.sqrt(np.maximum(ea * eb, 1e-12))
    idx = np.arange(P)
    sh = np.where(idx < n, idx, idx - P)
    return ncc, nn / float(n * n), sh


for k in "en":
    ncc, frac, sh = ncc_map(regs[k], regs["c"])
    for mo in (0.12, 0.25):
        ok = frac >= mo
        sc = np.where(ok, ncc * np.sqrt(frac), -9)
        flat = np.argsort(sc.ravel())[::-1][:200]
        seen = []
        for f in flat:
            iy, ix = np.unravel_index(f, sc.shape)
            if all(abs(iy - a) + abs(ix - b) > 6 for a, b in seen):
                seen.append((iy, ix))
            if len(seen) >= 4:
                break
        print("tile", k, "min_overlap", mo, [(int(sh[ix] * 5.872), int(sh[iy] * 5.872), round(float(ncc[iy, ix]), 3), round(float(frac[iy, ix]), 2)) for iy, ix in seen])
