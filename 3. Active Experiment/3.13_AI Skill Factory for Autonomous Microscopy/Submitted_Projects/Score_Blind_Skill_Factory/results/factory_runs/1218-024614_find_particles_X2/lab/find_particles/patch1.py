p = 'results/factory_runs/1218-024614_find_particles_X2/loop1/find_particles/try2/skill.py'
s = open(p).read()

# ---- _analyse: use _register / _axes
a = s.index("    # pairwise shifts between neighbours -> positions (least squares)")
b = s.index("    found = []\n    edge = 10")
new_mid = '''    N = len(tiles)
    if N == 0:
        return {"positions_nm": [], "n_tiles": 0, "error": "no tile could be acquired"}
    off, linked, eqs = _register(tiles)
    Rm = _axes(tiles, off, linked)
    axes_ok = Rm is not None
    Rimg = Rm if axes_ok else np.eye(2)  # stage vector -> image vector (row, col) is v_stage @ Rimg
'''
s = s[:a] + new_mid + s[b:]

reg_fn = '''
def _register(tiles):
    """tile origins (row, col in tile-0 pixels) by least squares over all pairwise shifts of overlapping tiles:
    grid neighbours, and every grid tile for the extra (hole filling) tiles. Returns (off, linked, eqs)."""
    idx = {t["ij"]: k for k, t in enumerate(tiles) if not t.get("extra")}
    eqs = []
    for k, t in enumerate(tiles):
        if t.get("extra"):
            for l, u in enumerate(tiles):
                if l != k and not u.get("extra"):
                    s_, pk, ncc = _shift(u["x"], t["x"])
                    if pk > 8 and ncc > 0.1:
                        eqs.append((l, k, -s_, ncc))
            continue
        i, j = t["ij"]
        for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
            if nb in idx:
                s_, pk, ncc = _shift(t["x"], tiles[idx[nb]]["x"])
                if pk > 8 and ncc > 0.1:
                    # feature at p in tile k is at p+s in tile nb -> origin of nb = origin of k - s
                    eqs.append((k, idx[nb], -s_, ncc))
    N = len(tiles)
    A = np.zeros((len(eqs) * 2 + 2, N * 2)); bb = np.zeros(len(eqs) * 2 + 2)
    for e, (k, l, s_, wt) in enumerate(eqs):
        for c in range(2):
            A[2 * e + c, 2 * l + c] = wt; A[2 * e + c, 2 * k + c] = -wt; bb[2 * e + c] = wt * s_[c]
    A[-2, 0] = 1; A[-1, 1] = 1
    off, *_ = np.linalg.lstsq(A, bb, rcond=None)
    off = off.reshape(N, 2)  # (row, col) origin of each tile in tile-0 pixel frame
    linked = {0}
    for _ in range(N):
        for (k, l, s_, wt) in eqs:
            if k in linked or l in linked:
                linked |= {k, l}
    return off, linked, eqs


def _axes(tiles, off, linked):
    """image (row, col) directions of stage +x and +y from the pure-axis steps of the grid raster -> Rimg or None"""
    ux, uy = np.zeros(2), np.zeros(2)
    for k in range(1, len(tiles)):
        if k not in linked or (k - 1) not in linked or tiles[k].get("extra") or tiles[k - 1].get("extra"):
            continue
        di = tiles[k]["ij"][0] - tiles[k - 1]["ij"][0]
        dj = tiles[k]["ij"][1] - tiles[k - 1]["ij"][1]
        v = off[k] - off[k - 1]
        nv = np.hypot(*v)
        if nv < 1:
            continue
        if di != 0 and dj == 0:
            ux += np.sign(di) * v / nv
        elif dj != 0 and di == 0:
            uy += np.sign(dj) * v / nv
    if not (np.hypot(*ux) > 0 and np.hypot(*uy) > 0):
        return None
    Bm = np.vstack([ux / np.hypot(*ux), uy / np.hypot(*uy)])  # rows: camera (row, col) direction of stage +x, +y
    U, _, Vt = np.linalg.svd(Bm)
    return U @ Vt


def _hole(tiles, px, n, half=3000.0, cell=100.0, margin=20):
    """Largest part of the +-half box (stage nm around tile 0's centre) that no registered tile covers.
    Returns (target stage vector nm or None, hole area um^2, {tile index: registered centre, stage nm})."""
    pxn = px * 1e9
    off, linked, _ = _register(tiles)
    Rimg = _axes(tiles, off, linked)
    if Rimg is None:
        return None, 0.0, {}
    c0 = (off[0] + (n - 1) / 2.0) * pxn @ Rimg.T
    cen = {k: (off[k] + (n - 1) / 2.0) * pxn @ Rimg.T - c0 for k in linked}
    g = np.arange(-half + cell / 2, half, cell)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    rel = np.stack([gx.ravel(), gy.ravel()], 1)
    inv = np.linalg.inv(Rimg.T)
    covered = np.zeros(len(rel), bool)
    for k, c in cen.items():
        pix = (rel - c) @ inv / pxn + (n - 1) / 2.0
        covered |= (pix[:, 0] > margin) & (pix[:, 0] < n - 1 - margin) & (pix[:, 1] > margin) & (pix[:, 1] < n - 1 - margin)
    hole = (~covered).reshape(gx.shape)
    lab, nl = ndi.label(hole)
    if nl == 0:
        return None, 0.0, cen
    sizes = ndi.sum(hole, lab, range(1, nl + 1))
    bi = int(np.argmax(sizes)) + 1
    area = float(sizes[bi - 1]) * cell * cell * 1e-6
    ii, jj = np.nonzero(lab == bi)
    q = int(np.argmin((ii - ii.mean()) ** 2 + (jj - jj.mean()) ** 2))
    return np.array([g[ii[q]], g[jj[q]]]), area, cen

'''
s = s.replace("\ndef _prep(d):", reg_fn + "\ndef _prep(d):", 1)

# ---- run: hole filling after the grid raster
old = "    # restore stage, condenser, magnification and focus\n"
new = '''    # the stage under-travels by a direction dependent, history dependent factor (0.6 - 1.0 of the command), so the
    # raster may leave strips of the +-3 um box uncovered: register, find the holes, fill them with extra tiles whose
    # command is scaled by the travel factor measured from the raster itself (actual centre / commanded step)
    n_extra = 0
    try:
        for _ in range(MAX_EXTRA):
            if len(tiles) < 4:
                break
            tgt, area, cen = _hole(tiles, px, n)
            if tgt is None or area < MIN_HOLE_UM2:
                break
            cmd_x, cmd_y, act_x, act_y = [], [], [], []
            for k, c in cen.items():
                if not tiles[k].get("extra"):
                    cmd_x.append(tiles[k]["ij"][0] * step_nm); cmd_y.append(tiles[k]["ij"][1] * step_nm)
                    act_x.append(c[0]); act_y.append(c[1])
            kk = min(cen, key=lambda q: np.hypot(*(cen[q] - tgt)))
            gain = []
            for c_, a_, ax in ((cmd_x, act_x, 0), (cmd_y, act_y, 1)):
                sgn = 1.0 if tgt[ax] >= cen[kk][ax] else -1.0
                num = [abs(av) for cv, av in zip(c_, a_) if cv * sgn > 0 and abs(cv) > 1.0]
                den = [abs(cv) for cv in c_ if cv * sgn > 0 and abs(cv) > 1.0]
                gain.append(float(np.clip(np.mean(num) / np.mean(den), 0.5, 1.1)) if den else 1.0)
            ck = cen[kk]
            base = np.array([tiles[kk]["cmd"][0], tiles[kk]["cmd"][1]])
            cmd = base + (tgt - ck) / np.array(gain)
            m.specimen.stage.absolute_move(StagePosition(x=x0 + cmd[0] * 1e-9, y=y0 + cmd[1] * 1e-9))
            d, px = _grab(m, n, exposure)
            n_img += 1
            n_extra += 1
            tiles.append(dict(ij=(99, n_extra), x=_prep(d), extra=True, cmd=(float(cmd[0]), float(cmd[1]))))
    except Exception:
        pass
    # restore stage, condenser, magnification and focus
'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace("        tiles.append(dict(ij=(i, j), x=_prep(d)))", "        tiles.append(dict(ij=(i, j), x=_prep(d), cmd=(i * step_nm, j * step_nm)))")
s = s.replace("K_SIGMA = 4.5 ", "MAX_EXTRA = 3          # extra tiles to fill holes of the +-3 um box\nMIN_HOLE_UM2 = 0.15    # smallest hole worth another image (um^2)\nK_SIGMA = 4.5 ", 1)
s = s.replace('"links": len(eqs), "axes_measured": axes_ok,', '"links": len(eqs), "axes_measured": axes_ok, "n_extra_tiles": sum(1 for t in tiles if t.get("extra")),')
open(p, 'w').write(s)
print('patched')
