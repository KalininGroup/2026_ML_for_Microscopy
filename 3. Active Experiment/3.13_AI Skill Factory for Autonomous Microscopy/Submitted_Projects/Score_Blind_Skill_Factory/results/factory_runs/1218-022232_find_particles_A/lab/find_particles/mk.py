R = '<repo>/results/factory_runs/1218-022232_find_particles_A/'
s = open(R + 'loop3/find_particles/try2/skill.py').read()
a = s.index('        for ij in order:')
b = s.index('        info["tile_z"]')
new = '''        for ij in order:
            done = False
            for shrink in (1.0, 0.8, 0.62):
                # a tile that cannot be registered is retaken closer to the placed tiles (more overlap)
                cmd = (ij[0] * step_cmd * shrink, ij[1] * step_cmd * shrink)
                img, _ = take(cmd)
                cmds[ij] = cmd
                cand = sorted(tiles.keys(), key=lambda k: abs(k[0] - ij[0]) + abs(k[1] - ij[1]))
                best = None
                for nb in cand[:4]:
                    a_img, a_off = tiles[nb]
                    dcmd = np.array(cmd) - np.array(cmds[nb])
                    pred = K @ dcmd
                    s, z = _register(a_img, img, tuple(pred), rad=150.0)
                    if s is None or z < MIN_Z:
                        s2, z2 = _register(a_img, img, tuple(pred), rad=300.0)
                        if s2 is not None and z2 > z:
                            s, z = s2, z2
                    if s is None or z < MIN_Z:
                        npred = float(np.hypot(pred[0], pred[1]))
                        for cs in _candidates(a_img, img, max(0.3 * npred, 20.0), 1.7 * npred + 20.0, k=8):
                            if np.hypot(cs[0] - pred[0], cs[1] - pred[1]) < 400.0 and cs[2] > z:
                                s, z = (cs[0], cs[1]), cs[2]
                    near_pred = s is not None and np.hypot(s[0] - pred[0], s[1] - pred[1]) < 50.0
                    if s is not None and (z >= MIN_Z or (z >= 7.0 and near_pred)):
                        if best is None or z > best[0]:
                            best = (z, a_off - np.array(s))
                        if z >= 3 * MIN_Z:
                            break
                if best is not None:
                    tiles[ij] = (img, best[1])
                    zt[ij] = round(best[0], 1)
                    done = True
                    break
            if not done:
                zt[ij] = -1.0
'''
s = s[:a] + new + s[b:]
open(R + 'loop3/find_particles/try3/skill.py', 'w').write(s)
