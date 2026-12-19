import importlib.util, json, sys, math
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
ROT = np.array([[0.108, 0.994], [0.994, -0.108]])
ROT = ROT / np.linalg.norm(ROT[:, 0])


def truth_px(D):
    px = D["px"]; cen = 511.5
    out = []
    for g in D["gt"]:
        v = ROT.T @ np.array([g["dx"], g["dy"]])      # image nm offset (rot orthogonal: inverse = transpose)
        out.append((cen + v[0] / px, cen + v[1] / px))
    return np.array(out)


def main():
    for seed in [int(s) for s in sys.argv[1:]]:
        D = json.load(open(LAB + f"k1_{seed}.json"))
        px = D["px"]; prm = D["params"]
        tp_xy = truth_px(D)
        gd = np.array([g["d"] for g in D["gt"]]); ga = np.array([g["asp"] for g in D["gt"]])
        pops = [g["raw"]["population"] for g in D["gt"]]
        lo, hi = prm["size_nm"]; alo, ahi = prm["aspect"]
        want = (gd >= lo) & (gd <= hi) & (ga >= alo) & (ga <= ahi)
        inside = (tp_xy[:, 0] > 8) & (tp_xy[:, 0] < 1016) & (tp_xy[:, 1] > 8) & (tp_xy[:, 1] < 1016)
        print("seed", seed, prm, "gt in frame", int(inside.sum()), "wanted in frame", int((want & inside).sum()))
        import collections
        print("  populations in frame:", collections.Counter([p for p, i in zip(pops, inside) if i]))
        res = {}
        for tag in ("a", "b"):
            d = np.load(LAB + f"k1_{seed}_{tag}.npy")
            rel = mod._flat(d)
            blobs, hf = mod._detect(rel, px, float(prm["aspect"][0]) < 2.0)
            res[tag] = blobs
            ok = [b for b in blobs if b["edge"] >= mod.EDGE_MARGIN_PX and not b["in_zone"]]
            # mapping check: offsets between detections and nearest truth
            bx = np.array([b["x"] for b in ok]); by = np.array([b["y"] for b in ok])
            if tag == "a":
                # find best global offset between truth (inside) and detections
                best = None
                for ox in range(-6, 7, 2):
                    for oy in range(-6, 7, 2):
                        t = tp_xy[inside] + [ox, oy]
                        n = 0
                        for x, y in t[:150]:
                            if np.min(np.hypot(bx - x, by - y)) < 3.0:
                                n += 1
                        if best is None or n > best[0]:
                            best = (n, ox, oy)
                print("  mapping check: best (n_near, ox, oy)", best)
            wanted = [b for b in ok if mod._wanted(b, prm["size_nm"], prm["aspect"], px)]
            # classify wanted blobs
            cls = collections.Counter()
            tpw = 0
            for b in wanted:
                dist = np.hypot(tp_xy[:, 0] - b["x"], tp_xy[:, 1] - b["y"]) * px
                tol = 0.5 * np.where(gd > 0, gd, 0) + 5
                j = int(np.argmin(dist - tol))      # closest relative to tolerance
                if dist[j] <= tol[j] and want[j]:
                    cls["TP"] += 1
                elif dist[j] <= max(tol[j], 15):
                    cls["real_other:" + pops[j] + ("_sz" if not (lo <= gd[j] <= hi) else "") + ("_asp" if not (alo <= ga[j] <= ahi) else "")] += 1
                else:
                    cls["no_particle"] += 1
            print("  frame", tag, "blobs", len(blobs), "ok", len(ok), "wanted", len(wanted), dict(cls))
            # recall
            ww = np.where(want & inside)[0]
            hit_any = hit_w = 0
            for j in ww:
                tol = 0.5 * gd[j] + 5
                if any(math.hypot(b["x"] - tp_xy[j, 0], b["y"] - tp_xy[j, 1]) * px <= tol for b in ok):
                    hit_any += 1
                if any(math.hypot(b["x"] - tp_xy[j, 0], b["y"] - tp_xy[j, 1]) * px <= tol for b in wanted):
                    hit_w += 1
            print("    recall: wanted truth", len(ww), "any blob", hit_any, "wanted blob", hit_w)
        # repeat-ability of wanted blobs between a and b
        wa = [b for b in res["a"] if b["edge"] >= 6 and not b["in_zone"] and mod._wanted(b, prm["size_nm"], prm["aspect"], px)]
        wb = [b for b in res["b"] if b["edge"] >= 6 and not b["in_zone"] and mod._wanted(b, prm["size_nm"], prm["aspect"], px)]
        bxb = np.array([b["x"] for b in wb]); byb = np.array([b["y"] for b in wb])
        rep = sum(1 for b in wa if len(wb) and np.min(np.hypot(bxb - b["x"], byb - b["y"])) < 4.0)
        print("  wanted blobs in a:", len(wa), "repeated in b within 4 px:", rep)


main()
