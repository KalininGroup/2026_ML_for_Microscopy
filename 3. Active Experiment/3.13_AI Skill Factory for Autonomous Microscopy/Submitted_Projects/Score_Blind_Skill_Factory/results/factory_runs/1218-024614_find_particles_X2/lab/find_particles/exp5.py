"""offline: new registration on stored tiles (exp4.pkl), with and without an injected wrong link."""
import pickle, time, importlib.util, math
import numpy as np

base = 'results/factory_runs/1218-024614_find_particles_X2/'
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod
new = load(base + 'loop2/find_particles/try2/skill.py', 'sk2')
old = load(base + 'loop2/find_particles/try1/skill.py', 'sk1')
data = pickle.load(open(base + 'lab/find_particles/exp4.pkl', 'rb'))
rng = np.random.default_rng(0)
for seed, dd in data.items():
    tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in dd["tiles"]]
    idx = {t["ij"]: k for k, t in enumerate(tiles)}
    N = len(tiles)
    eqs = []; t_new = 0; diffs = []
    for k, t in enumerate(tiles):
        i, j = t["ij"]
        for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
            if nb in idx:
                t0 = time.time()
                s, pk, ncc = new._shift(t["x"], tiles[idx[nb]]["x"])
                t_new += time.time() - t0
                so, pko, nccо = old._shift(t["x"], tiles[idx[nb]]["x"])
                diffs.append(float(np.hypot(*(s - so))))
                eqs.append((k, idx[nb], -s, ncc))
    print("seed", seed, "links", len(eqs), "new _shift total %.1fs" % t_new, "max |new-old| shift px %.2f" % max(diffs))
    off, kept, nd, res = new._solve_links(eqs, N)
    print("  clean: dropped", nd, "res max %.2f median %.2f" % (max(res), np.median(res)))
    off0 = off.copy()
    # inject one wrong link at a time (random wrong shift of 30-300 px) and check rejection and tile positions
    bad_ok = 0; trials = 0
    for e in range(len(eqs)):
        eq2 = list(eqs)
        k, l, s, w = eq2[e]
        ang = rng.uniform(0, 2 * math.pi); mag = rng.uniform(30, 300)
        eq2[e] = (k, l, s + mag * np.array([math.cos(ang), math.sin(ang)]), w)
        off2, kept2, nd2, res2 = new._solve_links(eq2, N)
        err = np.abs(off2 - off0).max()
        trials += 1
        bad_ok += err < 3.0
        if err >= 3.0:
            print("   injected link", e, "mag %.0f" % mag, "-> max tile offset error %.1f px, dropped %d" % (err, nd2))
    print("  injected-bad-link trials: %d / %d recovered to < 3 px" % (bad_ok, trials))
    # two wrong links
    ok2 = 0; tr2 = 0
    for e in range(0, len(eqs) - 1, 2):
        eq2 = list(eqs)
        for q in (e, e + 1):
            k, l, s, w = eq2[q]
            ang = rng.uniform(0, 2 * math.pi); mag = rng.uniform(30, 300)
            eq2[q] = (k, l, s + mag * np.array([math.cos(ang), math.sin(ang)]), w)
        off2, kept2, nd2, res2 = new._solve_links(eq2, N)
        tr2 += 1; ok2 += np.abs(off2 - off0).max() < 3.0
    print("  two-bad-links trials: %d / %d recovered" % (ok2, tr2))
    # axes
    vx, vy = [], []
    for k in range(1, N):
        di = tiles[k]["ij"][0] - tiles[k - 1]["ij"][0]; dj = tiles[k]["ij"][1] - tiles[k - 1]["ij"][1]
        v = off0[k] - off0[k - 1]; nv = np.hypot(*v)
        if di != 0 and dj == 0: vx.append(np.sign(di) * v / nv)
        elif dj != 0 and di == 0: vy.append(np.sign(dj) * v / nv)
    print("  axis x", new._axis_dir(vx)[1:], "axis y", new._axis_dir(vy)[1:])
