B = "results/factory_runs/1218-022526_find_particles_E/"
s = open(B + "loop2/find_particles/try0/skill.py").read()
a = s.index("    found = []\n    edge = 10")
b = s.index("    # merge duplicates")
new = '''    found = []
    edge = 10
    allraw = []  # every raw detection (any class) in the common frame: (tile, vx, vy)
    cand = []
    for k, t in enumerate(tiles):
        if k not in linked:
            continue
        for det in _detect(t["x"], px):
            r, c = det[:2]
            pr = off[k, 0] + r - (n - 1) / 2.0
            pc = off[k, 1] + c - (n - 1) / 2.0
            v = np.array([pr, pc]) * pxn @ Rimg.T
            de = min(r, c, n - 1 - r, n - 1 - c)
            allraw.append((k, v[0], v[1]))
            ca = _classify(*det[2:], rule=rule)
            if ca is None or de < edge:
                continue
            cand.append((k, v, ca, de, det, pr, pc))
    rod_query = aspect[0] >= 2.0
    for (k, v, ca, de, det, pr, pc) in cand:
        eqd, a = ca
        if rod_query:
            # second look: if another registered tile also covers this spot well inside its frame, a real particle
            # must be detected there too (noise blobs and fringe merges are not reproducible between exposures)
            tol = max(0.5 * eqd, 15.0)
            seen_by_other, covered = False, False
            for k2 in range(N):
                if k2 == k or k2 not in linked:
                    continue
                r2 = pr + off[k, 0] - off[k2, 0] + (n - 1) / 2.0
                c2 = pc + off[k, 1] - off[k2, 1] + (n - 1) / 2.0
                m2 = 40 + 0.5 * eqd / pxn
                if m2 <= r2 <= n - 1 - m2 and m2 <= c2 <= n - 1 - m2:
                    covered = True
                    if any(q[0] == k2 and math.hypot(q[1] - v[0], q[2] - v[1]) < tol for q in allraw):
                        seen_by_other = True
                        break
            if covered and not seen_by_other:
                continue
        found.append((v[0], v[1], eqd, a, de) + tuple(det[2:]))
'''
out = s[:a] + new + s[b:]
out = out.replace('"""find_particles: locate', '"""find_particles: locate', 1)
out = out.replace("  Limitation: the readback", "- Rod queries (aspect min >= 2): a candidate inside the overlap of another registered tile is kept only if that tile\n  also detects something there (second look; noise and fringe merges do not repeat).\n  Limitation: the readback", 1)
open(B + "loop2/find_particles/try2/skill.py", "w").write(out)
