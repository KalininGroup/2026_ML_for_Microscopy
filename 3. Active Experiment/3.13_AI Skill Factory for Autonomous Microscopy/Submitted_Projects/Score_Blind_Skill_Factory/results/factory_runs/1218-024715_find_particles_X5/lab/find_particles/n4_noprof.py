"""n4: how many needle blobs lack a profile, and how do they compare with truth (development only)."""
import json
import numpy as np
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
for seed in [401, 210, 178]:
    D = json.load(open(LAB + f"n1_{seed}.json"))
    gt = [g for g in D["gt"] if g["raw"].get("population") == "ZnO rod"]
    gx = np.array([g["x"] for g in gt]); gy = np.array([g["y"] for g in gt])
    n_np = n_p = 0; mt_np = mt_p = 0; rel = []
    for b in D["blobs"]:
        if not b["needle"] or not b["edge_ok"] or b["in_zone"]:
            continue
        has = b.get("pw") is not None
        n_p += has; n_np += (not has)
        d = np.hypot(gx - b["x"], gy - b["y"]); j = int(np.argmin(d))
        if d[j] <= 12:
            mt_p += has; mt_np += (not has)
            if not has:
                fe = (1.5 * max(b["width"], 1) ** 2 * b["len"]) ** (1 / 3)
                rel.append((gt[j]["d"], fe))
    rel = np.array(rel)
    print("seed", seed, "needle blobs with profile", n_p, "without", n_np, "| matched to truth rods: with", mt_p, "without", mt_np,
          "| no-profile foot/true median %.2f" % (np.median(rel[:, 1] / rel[:, 0]) if len(rel) else float("nan")))
