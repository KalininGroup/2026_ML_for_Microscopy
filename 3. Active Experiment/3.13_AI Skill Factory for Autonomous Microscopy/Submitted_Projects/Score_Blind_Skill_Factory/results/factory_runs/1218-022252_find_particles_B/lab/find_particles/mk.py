base = '<repo>/results/factory_runs/1218-022252_find_particles_B/'
s = open(base + 'loop3/find_particles/try0/skill.py').read()
s = s.replace('step_nm=2000.0', 'step_nm=1500.0')
a = s.index('            found.append((v[0], v[1], eqd, a, de)')
b = s.index('    pos = []')
new = '''            found.append((v[0], v[1], eqd, a, de, k, r, c) + tuple(det[2:]))
    # two-view check: the 1500 nm step makes most places visible in two tiles; a candidate lying well inside
    # another tile must also be found there with a consistent size and aspect, otherwise it is noise / a merge
    confirmed = []
    for f in found:
        cover, agree = 0, 0
        for l in range(len(tiles)):
            if l == f[5] or l not in linked:
                continue
            pv = np.array([f[0], f[1]]) @ Rimg / pxn
            rl = pv[0] - off[l, 0] + (n - 1) / 2.0
            cl_ = pv[1] - off[l, 1] + (n - 1) / 2.0
            if min(rl, cl_, n - 1 - rl, n - 1 - cl_) < 40:
                continue
            cover += 1
            for g in found:
                if g[5] == l and math.hypot(g[0] - f[0], g[1] - f[1]) < max(0.5 * max(f[2], g[2]), 15.0) \\
                        and abs(g[2] - f[2]) <= 0.3 * f[2] and abs(g[3] - f[3]) <= 0.35 * f[3]:
                    agree += 1
                    break
        if cover == 0 or agree > 0:
            confirmed.append(f)
    found = confirmed
    # merge duplicates from overlaps: keep the copy farthest from its tile edge
    found.sort(key=lambda f: -f[4])
    kept = []
    for f in found:
        if all(math.hypot(f[0] - g[0], f[1] - g[1]) > max(0.5 * max(f[2], g[2]), 12.0) for g in kept):
            kept.append(f)
'''
s = s[:a] + new + s[b:]
s = s.replace('[float(v) for v in f[2:]]', '[float(v) for v in f[2:5]]')
s = s.replace('- Positions = start', '- Two-view check: with a 1500 nm step each point is mostly seen in two tiles; a candidate must be re-found\n  there with consistent size and aspect.\n- Positions = start')
open(base + 'loop3/find_particles/try2/skill.py', 'w').write(s)
