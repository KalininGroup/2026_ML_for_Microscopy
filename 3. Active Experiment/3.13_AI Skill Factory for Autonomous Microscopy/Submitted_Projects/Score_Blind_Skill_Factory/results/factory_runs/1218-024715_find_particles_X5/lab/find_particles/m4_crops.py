"""m4: crops of true rods (in window and just below) at -4 um and -1.5 um."""
import importlib.util, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
seed = int(sys.argv[1]); lo = float(sys.argv[2]); hi = float(sys.argv[3])
spec = importlib.util.spec_from_file_location("skill_fp", "results/factory_runs/1218-024715_find_particles_X5/loop3/find_particles/try0/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = json.load(open(LAB + f"m3_{seed}.json")); px = D["px"]
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])
rels = {k: mod._flat(np.load(LAB + f"m3_{seed}_{k}.npy")) for k in "ac"}
rods = []
for g in D["gt"]:
    if g["pop"] != "ZnO rod":
        continue
    v = ROT.T @ np.array([g["dx"], g["dy"]]) / px + 511.5
    if 50 < v[0] < 974 and 50 < v[1] < 974 and (lo * 0.8 <= g["d"] <= hi * 1.2):
        rods.append((g, v))
rods.sort(key=lambda t: t[0]["d"])
sel = rods[:: max(1, len(rods) // 8)][:8]
fig, axs = plt.subplots(3, len(sel), figsize=(2.6 * len(sel), 8))
for j, (g, v) in enumerate(sel):
    for i, k in enumerate("ac"):
        r = rels[k]
        x0, y0 = int(v[0]) - 40, int(v[1]) - 40
        crop = r[max(y0, 0):y0 + 80, max(x0, 0):x0 + 80]
        axs[i, j].imshow(crop, cmap="gray", vmin=-0.08, vmax=0.08)
        axs[i, j].set_title("d=%.0f L=%.0f w=%.0f" % (g["d"], g["size"]["L"], g["size"]["d"]), fontsize=7)
        axs[i, j].axis("off")
    # energy map
    r = rels["a"]
    hp = r - mod.ndi.gaussian_filter(r, mod.HP_SIGMA_NM / px)
    rms = np.sqrt(mod.ndi.gaussian_filter(hp ** 2, mod.ENERGY_SIGMA_NM / px))
    x0, y0 = int(v[0]) - 40, int(v[1]) - 40
    axs[2, j].imshow(rms[max(y0, 0):y0 + 80, max(x0, 0):x0 + 80], cmap="magma")
    axs[2, j].axis("off")
plt.tight_layout()
plt.savefig(LAB + f"m4_crops_{seed}.png", dpi=80)
print("saved", len(sel))
