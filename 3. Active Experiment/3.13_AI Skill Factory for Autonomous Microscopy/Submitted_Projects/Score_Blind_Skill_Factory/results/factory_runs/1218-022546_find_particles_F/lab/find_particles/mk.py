R = '<repo>/results/factory_runs/1218-022546_find_particles_F/'
s = open(R + 'loop2/find_particles/try0/skill.py').read()
a = s.index('    # camera <-> stage axes')
b = s.index('    U, _, Vt = np.linalg.svd(B)')
new = '''    # camera <-> stage axes: least-squares fit of the registered tile offsets (pixels) against the commanded grid
    # indices; row 0 / 1 of K = image displacement per +x / +y step. Only directions are used (travel error
    # changes lengths, not directions). Poor registrations (low NCC) are rejected before the fit, and tiles
    # whose offset deviates strongly from the fit are dropped and the fit repeated.
    use = sorted(linked)
    ok = False
    B = np.eye(2)
    K = None
    for _ in range(3):
        if len(use) < 4:
            break
        G = np.array([[tiles[k]["ij"][0], tiles[k]["ij"][1]] for k in use], dtype=float)
        O = np.array([off[k] for k in use])
        K, *_ = np.linalg.lstsq(G, O, rcond=None)
        res_ = np.hypot(*(O - G @ K).T)
        lim = max(0.25 * step_px, 3.0 * float(np.median(res_)))
        keep = [k for k, rr_ in zip(use, res_) if rr_ <= lim]
        if len(keep) == len(use) or len(keep) < 4:
            break
        use = keep
    if K is not None and len(use) >= 4:
        nx, ny = np.hypot(*K[0]), np.hypot(*K[1])
        if nx > 1 and ny > 1:
            B = np.vstack([K[0] / nx, K[1] / ny])
            ok = bool(abs(float(B[0] @ B[1])) < 0.35)
'''
s = s[:a] + new + s[b:]
s = s.replace('def _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug=False, rule=None):',
              'def _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug=False, rule=None, step_px=600.0):')
s = s.replace('"image_to_stage": Rimg.T.tolist(), "links": len(eqs)}',
              '"image_to_stage": Rimg.T.tolist(), "links": len(eqs), "frame_measured": ok}')
s = s.replace('res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug)',
              'res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug, step_px=step_nm / (px * 1e9))')
s = s.replace('if pk > 8 and ncc > 0.1:', 'if pk > 8 and ncc > 0.3:')
open(R + 'loop2/find_particles/try3/skill.py', 'w').write(s)
