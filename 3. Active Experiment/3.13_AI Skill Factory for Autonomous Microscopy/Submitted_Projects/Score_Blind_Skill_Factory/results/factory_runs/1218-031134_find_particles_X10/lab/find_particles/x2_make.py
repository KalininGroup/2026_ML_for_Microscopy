p = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
s = open(p + "x1_analyse.py").read()
s = s.replace("try1/skill.py", "try2/skill.py").replace("x1_seed", "x2_seed").replace("x1_rows", "x2_rows")
old = '    dets = [o for o in dets if o["edge"] > 1 and abs(o["pos"][0]) <= 3000 and abs(o["pos"][1]) <= 3000]'
new = '''    dmin = k_det * (mod.DEPTH_FACTOR_ELONG if amax >= 2.1 else mod.DEPTH_FACTOR)
    dets = [o for o in dets if o["edge"] > 1 and o["depth"] >= dmin]
    dets.sort(key=lambda o: -o["edge"])
    kept = []
    for o in dets:
        o["eqd"], o["asp"] = mod._size(o, pix, o["s_px"])
        if any(math.hypot(*(o["pos"] - kk["pos"])) < max(6.0, 0.5 * min(o["eqd"], kk["eqd"])) for kk in kept):
            continue
        kept.append(o)
    dets = [o for o in kept if abs(o["pos"][0]) <= 3000 and abs(o["pos"][1]) <= 3000]'''
assert old in s
s = s.replace(old, new)
s = s.replace('(0.75 if o["asp"] >= 2.1 else 0.85) * lo', '0.85 * lo')
open(p + "x2_analyse.py", "w").write(s)
