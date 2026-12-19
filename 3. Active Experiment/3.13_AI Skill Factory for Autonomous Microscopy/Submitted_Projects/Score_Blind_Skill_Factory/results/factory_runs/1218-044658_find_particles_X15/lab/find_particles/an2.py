import pickle, sys, math
import numpy as np
LAB = "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"
seed = int(sys.argv[1])
pk = pickle.load(open(LAB + "exp1_%d.pkl" % seed, "rb"))
lo, hi = pk["params"]["size_nm"]; alo, ahi = pk["params"]["aspect"]
P = pk["particles"]
det = np.array(pk["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth
px = np.array([[p["x"], p["y"]] for p in P])
inw = (det[:, 2] >= lo) & (det[:, 2] <= hi) & (det[:, 3] >= alo / 1.2) & (det[:, 3] <= ahi * 1.2)
print("returned-by-window", inw.sum())
for r in det[inw]:
    d = np.hypot(px[:, 0] - r[0], px[:, 1] - r[1])
    k = int(np.argmin(d)); p = P[k]
    wantedp = lo <= p["D"] <= hi and alo <= p["a"] <= ahi
    ok = d[k] <= 0.5 * p["D"] + 5 and wantedp
    if not ok:
        raw = p["raw"]
        # tilt: angle of rod axis to image plane from orientation matrix col? print beam_direction_uvw
        print("FP det D=%5.1f a=%4.1f l=%4.0f w=%3.0f fill=%.2f dep=%5.1f | nearest true %s d=%5.1f D=%5.1f L=%s dist=%4.0f" % (
            r[2], r[3], r[6], r[7], r[8], r[9], raw["shape"], raw["size_nm"].get("d", raw["size_nm"].get("a", 0)), p["D"],
            raw["size_nm"].get("L", "-"), d[k]))
# relation between tilt and detection for true rods
print("---- all true rods with D in [30,80]: detection features vs tilt")
for p in P:
    raw = p["raw"]
    if raw["shape"] != "rod" or not (30 <= p["D"] <= 80):
        continue
    d = np.hypot(det[:, 0] - p["x"], det[:, 1] - p["y"])
    k = int(np.argmin(d))
    R = np.array(raw["orientation_matrix"])
    # beam direction in the crystal frame is given; use the rod axis (assume crystal c-axis = third column?) -> report elevation guess
    bd = np.array(raw["beam_direction_uvw"]); bd = bd / np.linalg.norm(bd)
    print("D=%5.1f d=%5.1f L=%6.1f | det dist %4.0f D=%5.1f a=%4.1f l=%4.0f w=%3.0f fill=%.2f dep=%6.1f area=%6.0f  |beam.uvw z|=%.2f" % (
        p["D"], raw["size_nm"]["d"], raw["size_nm"]["L"], d[k], det[k, 2], det[k, 3], det[k, 6], det[k, 7], det[k, 8], det[k, 9], det[k, 5], abs(bd[2])))
