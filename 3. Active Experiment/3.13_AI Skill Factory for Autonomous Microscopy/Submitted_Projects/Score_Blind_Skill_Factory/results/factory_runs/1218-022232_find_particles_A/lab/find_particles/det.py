import numpy as np, importlib.util, math
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s", "<repo>/results/factory_runs/1218-022232_find_particles_A/loop3/find_particles/try2/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
K = np.array([[-0.0343, -0.2939], [-0.3144, -0.00825]])
u0 = K[:, 0] / np.linalg.norm(K[:, 0]); u1 = K[:, 1] / np.linalg.norm(K[:, 1])
O = np.column_stack([u0, -np.array([-u0[1], u0[0]])])
print("O", O, np.linalg.det(O))
z = np.load(LAB + "dump_177.npz")
T = z["T"]; size = z["size"]; asp = z["aspect"]
print(size, asp, len(T))
g = S._prep(z["imgs"][0])
bl = S._detect(g, 2.936, size[0])
print("blobs", len(bl))
Ot = (-O).T
tp = 0
rows = []
for (c, r, ed, a) in bl:
    X = 2.936 * (Ot @ (np.array([c, r]) - 512))
    dmin, Dm = 1e9, 0
    for tx, ty, D in T:
        dd = math.hypot(tx - X[0], ty - X[1])
        if dd < dmin:
            dmin, Dm = dd, D
    rows.append((ed, a, dmin, Dm))
rows = np.array(rows)
inbox = np.array([True] * len(rows))
m = rows[:, 2] <= 0.5 * rows[:, 3] + 5
print("matched", m.sum(), "of", len(rows))
print("matched ed/asp:", np.round(rows[m][:15, :2], 1).tolist())
print("nearest dist median (all)", np.median(rows[:, 2]))
# true T inside tile 0 field
Tin = [(tx, ty) for tx, ty, D in T if abs(tx) < 1400 and abs(ty) < 1400]
print("T in field", len(Tin))
