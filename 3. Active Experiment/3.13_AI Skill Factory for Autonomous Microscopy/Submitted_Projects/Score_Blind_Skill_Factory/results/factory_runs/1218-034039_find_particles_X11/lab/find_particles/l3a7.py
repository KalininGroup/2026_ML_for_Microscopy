import sys, math
exec(open("<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/l3a6.py").read().split("for (sm, k, cr) in")[0])
dets = detect(1.0, 3.0, 2, 10.0)
keep = []
for dd in dets:
    d_eq, asp, kind = S._measure(dd, px)
    if lo * 0.85 <= d_eq <= hi * 1.15 and 0.75 <= asp <= 1.84 and not (dd["area"] >= 30 and dd["solidity"] < 0.7):
        keep.append((dd["col"], dd["row"], d_eq))
K = np.array(keep)
Tw = np.stack([tcol[Wi], trow[Wi]], 1)
best = []
for dx in range(-40, 41, 3):
    for dy in range(-40, 41, 3):
        tp = 0
        used = set()
        for c in K:
            if not (150 < c[0] < 1898 and 150 < c[1] < 1898):
                continue
            dd_ = np.hypot((Tw[:, 0] + dx - c[0]) * px, (Tw[:, 1] + dy - c[1]) * px)
            ok = np.where(dd_ <= 0.5 * P[Wi, 2] + 5)[0]
            ok = [i for i in ok if i not in used]
            if ok:
                used.add(ok[0]); tp += 1
        best.append((tp, dx, dy))
best.sort(reverse=True)
print("best shifts (tp, dx_px, dy_px):", best[:6], " at zero:", [b for b in best if b[1] == 0 and b[2] == 0])
