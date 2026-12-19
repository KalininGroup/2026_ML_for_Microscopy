"""p3: coverage multiplicity of each true wanted particle by the registered tiles (development only)."""
import json, math, sys
import numpy as np
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
PX = 2.93603396
name = sys.argv[1]
D = json.load(open(LAB + name + ".json"))
out = D["out"]
rot = np.array(out["image_to_stage_rotation"])
shifts = {int(k): v for k, v in out["tile_shifts_px"].items()}
gt = D["gt"]
lo, hi = D["params"]["size_nm"]; alo, ahi = D["params"]["aspect"]
x0, y0 = D["start"]
cen = 511.5
want = [g for g in gt if lo <= g["d"] <= hi and alo <= g["asp"] <= ahi and abs(g["x"] - x0) <= 3000 and abs(g["y"] - y0) <= 3000]
blobs = D["blobs"]
bx = np.array([[b["x"], b["y"]] for b in blobs])
rows = []
for g in want:
    st = np.array([g["x"] - x0, g["y"] - y0])
    img = (np.linalg.inv(rot) @ st) / PX + cen        # px in tile-0 frame
    mult = 0
    for k, (tx, ty) in shifts.items():
        px_, py_ = img[0] - tx, img[1] - ty
        if 40 < px_ < 1024 - 40 and 40 < py_ < 1024 - 40:
            mult += 1
    tol = 0.5 * g["d"] + 5
    dd = np.hypot(bx[:, 0] - g["x"], bx[:, 1] - g["y"])
    nb = int((dd <= max(tol, 60)).sum())
    rows.append((mult, nb))
rows = np.array(rows)
print(name, "true", len(want), "coverage multiplicity (40px margin) histogram", np.bincount(rows[:, 0]))
print("with no blob nearby: multiplicities", rows[rows[:, 1] == 0][:, 0].tolist())
print("pos of true without blob:", [(round(g["x"] - x0), round(g["y"] - y0), round(g["d"])) for g, r in zip(want, rows) if r[1] == 0])
