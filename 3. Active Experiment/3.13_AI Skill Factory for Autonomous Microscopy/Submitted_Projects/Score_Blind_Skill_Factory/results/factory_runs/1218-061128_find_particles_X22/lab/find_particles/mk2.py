"""mk2: build try2/skill.py from try0/skill.py (best version) with the duplicate-averaging patch."""
BASE = "<repo>/results/factory_runs/1218-061128_find_particles_X22/"
s = open(BASE + "loop1/find_particles/try0/skill.py").read()

old = """    # merge duplicates from overlaps: keep the copy farthest from its tile edge
    raw.sort(key=lambda f: -f[2])
    kept = []
    kx = np.empty(len(raw)); ky = np.empty(len(raw)); nk = 0
    for f in raw:
        rad = max(0.5 * f[4], 12.0)
        if nk == 0 or float(np.min((kx[:nk] - f[0]) ** 2 + (ky[:nk] - f[1]) ** 2)) > rad * rad:
            kept.append(f); kx[nk] = f[0]; ky[nk] = f[1]; nk += 1
"""
new = """    # merge duplicates from overlaps. The position and border distance are those of the copy farthest from its tile
    # edge; the shape numbers (area, l, w, fill, depth) are the MEDIAN over all complete copies of the same body
    # (mean for two copies): each copy has its own pixel-sampling phase and noise, so the copies are independent
    # measurements of the same width and length, and their median has less scatter than a single copy.
    raw.sort(key=lambda f: -f[2])
    groups = []
    kx = np.empty(len(raw)); ky = np.empty(len(raw)); nk = 0
    for f in raw:
        rad = max(0.5 * f[4], 12.0)
        if nk:
            d2 = (kx[:nk] - f[0]) ** 2 + (ky[:nk] - f[1]) ** 2
            j = int(np.argmin(d2))
            if float(d2[j]) <= rad * rad:
                groups[j].append(f)
                continue
        groups.append([f]); kx[nk] = f[0]; ky[nk] = f[1]; nk += 1
    kept = []
    n_copies = 0
    for g in groups:
        f = list(g[0])
        if len(g) > 1:
            n_copies += 1
            arr = np.array(g, dtype=float)
            for ix in (3, 4, 5, 6, 7):
                f[ix] = float(np.median(arr[:, ix]))
        kept.append(tuple(f))
"""
assert old in s
s = s.replace(old, new)
old2 = """           "rejected_by_cut": cuts, "rod_query": bool(rod_query),"""
new2 = """           "rejected_by_cut": cuts, "rod_query": bool(rod_query), "bodies_with_several_copies": n_copies,"""
assert old2 in s
s = s.replace(old2, new2)
open(BASE + "loop1/find_particles/try2/skill.py", "w").write(s)
print("written", len(s.splitlines()))
