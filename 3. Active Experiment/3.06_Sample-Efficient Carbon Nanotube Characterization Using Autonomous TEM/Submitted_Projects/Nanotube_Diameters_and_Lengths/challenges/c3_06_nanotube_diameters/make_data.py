"""Training frames from randomised specimens (ours, not the challenge's): python make_data.py MODE N_FRAMES SEED OUT.npz
Each frame is stored with a map of object indices and, per object, the mean ln(diameter/nm) and the number of tubes."""
import sys
import cv2
import numpy as np
import temtwin
from scope_modes import MODES, N, normalise

PER_SAMPLE = 8


def specimen(r, name):
    kinds = []
    for _ in range(r.integers(1, 4)):
        d = float(np.exp(r.uniform(np.log(0.45), np.log(24))))
        walls = [1, 1] if d < 1.2 else ([int(r.integers(1, 3))] * 2 if d < 2.6 else [2, int(r.integers(3, 10))])
        # Thick tubes never bundle; the simulator's slab height grows with d x bundle, and its cost with the height.
        pb, nb = (r.uniform(0, .8), r.uniform(1.2, 10 if d < 2.6 else 4)) if d < 5 else (0.0, 1.0)
        kinds.append(f"[[cnt.kind]]\nweight = {r.uniform(.3,1):.3f}\nd = [{d:.4f}, {r.uniform(.1,.35):.3f}]\nwalls = {walls}\n"
                     f"bundle = [{pb:.3f}, {nb:.2f}]\nbend = {np.exp(r.uniform(np.log(400), np.log(7000))):.0f}\n")
    return f"""name = "{name}"
contam = 2e-5
[[part]]
box = [[-1000000, -1000000, 0], [1000000, 1000000, 3]]
amorphous = [[6, 100]]
structure = "carbon"
holes = [500, 1400]
[[cnt]]
seed = {r.integers(1, 2**47)}
area = [[-1000000, -1000000], [1000000, 1000000]]
z = 3
density = {np.exp(r.uniform(np.log(.2), np.log(2))):.3f}
clump = [0.5, 15]
length = [{np.exp(r.uniform(np.log(300), np.log(3200))):.0f}, {r.uniform(.3,.5):.2f}]
catalyst = [26, 0.359, {r.uniform(.1,.5):.2f}]
soot = [{r.uniform(2,6):.2f}, 1.5]
""" + "".join(kinds)


def label(truth, frame, min_px):
    """Index map (0: background, k: object k) and the object table [mean ln d, number of tubes, smallest d, length]."""
    o = truth.obs()
    h = frame.dx * N / 2
    x0, y0 = o["obs.view_x"] - h, o["obs.view_y"] - h
    groups = {}
    for t in truth.tubes(x0, y0, x0 + 2 * h, y0 + 2 * h):
        groups.setdefault(t["bundle"] or t["strand"], []).append(t)
    idx, table = np.zeros((N, N), np.uint8), []
    for ts in sorted(groups.values(), key=lambda ts: -ts[0]["outer"])[:250]:
        strands = {t["strand"]: t["outer"] * 1e9 for t in ts}
        table.append([np.mean(np.log(list(strands.values()))), len(strands), min(strands.values()), ts[0]["length"] * 1e6])
        for t in ts:
            p = [(int(round((t[e][0] - x0) / frame.dx)), int(round((t[e][1] - y0) / frame.dx))) for e in "ab"]
            cv2.line(idx, *p, len(table), max(min_px, int(round(t["outer"] / frame.dx))))
    return idx, np.array(table, np.float32).reshape(-1, 4)


def main(mode, count, seed, out):
    r = np.random.default_rng(seed)
    X, Y, T = [], [], []
    while len(X) < count:
        name = f"rand-{seed}-{len(X)}"
        scope, truth = temtwin.open(name, samples=[specimen(r, name)], seed=int(r.integers(1 << 30)), n=N,
                                    stage_speed=1.0)  # instant moves: only for training data
        scope.set(MODES[mode])
        for _ in range(PER_SAMPLE):
            x, y = r.uniform(-9e-4, 9e-4, 2)
            if mode == "zoom":
                near = truth.tubes(x - 3e-6, y - 3e-6, x + 3e-6, y + 3e-6)
                if near and r.random() < .95:
                    byd = {}
                    for t in near:
                        byd.setdefault(t["bundle"] or t["strand"], []).append(t)
                    g = list(byd.values())[r.integers(len(byd))]
                    t = g[r.integers(len(g))]
                    x, y = (np.array(t["a"]) + t["b"])[:2] / 2 + r.normal(0, 3e-8, 2)
            scope.move_to(float(x), float(y), dt=0.5)
            f = scope.acquire()
            i, t = label(truth, f, 5 if mode == "survey" else 7)
            X.append(np.round(normalise(f.data) * 10).astype(np.int16)), Y.append(i), T.append(t)
    obj = np.zeros((len(X), 251, 4), np.float32)
    for k, t in enumerate(T):
        obj[k, 1:len(t) + 1] = t
    np.savez(out, x=np.stack(X), y=np.stack(Y), obj=obj)
    print(out, len(X), "objects", sum(map(len, T)))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
