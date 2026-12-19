import sys, math, numpy as np, importlib.util, json, types
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s", "<repo>/results/factory_runs/1218-022232_find_particles_A/loop3/find_particles/try2/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
S.PROBE_NM = 1500.0
S.TARGET_STEP_NM = 1100.0


class NS:
    pass


for seed in [int(a) for a in sys.argv[1:]]:
    z = np.load(LAB + "dump_%d.npz" % seed)
    imgs, cmds, T = z["imgs"], z["cmds"], z["T"]
    state = {"cmd": np.zeros(2)}
    m = NS(); m.specimen = NS(); m.specimen.stage = NS(); m.optics = NS(); m.optics.intensity = 0.45

    class Pos:
        x = 0.0; y = 0.0
    m.specimen.stage.position = Pos()

    def mv(pos):
        state["cmd"] = np.array([pos.x, pos.y]) * 1e9
    m.specimen.stage.absolute_move = mv

    def acq(cam, n, t):
        k = int(np.argmin(np.hypot(*(cmds - state["cmd"]).T)))
        d = imgs[k]
        if n != 1024:
            d = d[::1024 // n, ::1024 // n]
        o = NS(); o.data = d; o.metadata = NS(); o.metadata.binary_result = NS(); o.metadata.binary_result.pixel_size = NS()
        o.metadata.binary_result.pixel_size.x = 2.936e-9 * 1024 / n
        return o
    m.acquisition = NS(); m.acquisition.acquire_camera_image = acq
    out = S.run(m, size_nm=list(z["size"]), aspect=list(z["aspect"]))
    pos = np.array(out["positions_nm"]).reshape(-1, 2)
    used = set(); tp = 0
    for x, y in pos:
        for i, (tx, ty, D) in enumerate(T):
            if i not in used and math.hypot(tx - x, ty - y) <= 0.5 * D + 5:
                used.add(i); tp += 1; break
    prec = tp / max(len(pos), 1); rec = tp / len(T)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    print(seed, "found", len(pos), "true", len(T), "tp", tp, "f1", round(f1, 3))
    print(json.dumps(out["measured"], default=float))
