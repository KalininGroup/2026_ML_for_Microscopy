SRC = "<repo>/results/factory_runs/1218-031134_find_particles_X10/loop4/find_particles/try1/skill.py"
DST = "<repo>/results/factory_runs/1218-031134_find_particles_X10/loop4/find_particles/try2/skill.py"
s = open(SRC).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60])
    s = s.replace(old, new)


# ---- docstring: new item 6b
rep('''7. Sizing is blur aware.''', '''6b. Shape and closing gates on the outline path (try 2). A particle is a convex body, so its filled outline is nearly
   convex (solidity = area / convex-hull area >= ~0.75), while speckle clusters, chains of fragments and touching
   particles that were merged by the closing are ragged (solidity ~0.3-0.6). Objects with solidity below
   SOLIDITY_MIN = 0.7 are rejected. Offline, on ONE recorded start-view tile per request (development replays on the
   twin, single tile, ~35-50 wanted particles each: a rough proxy, not a measurement of the final score) this raised
   the F1 of a 20-60 nm rod tile from 0.71 to 0.85 and of a 10-30 nm rod tile from 0.54 to 0.73; for a 10-30 nm rod
   tile 47 of the 57 wrong in-window objects sat on REAL but unwanted particles (not noise), which is why a contrast
   gate would not help and a shape / size gate does. The upper size limit of the outline window is 1.1 x hi for rods
   (was 1.3): on the same tile it removed another ~5 wrong objects and no wanted one (wanted rods measured <= 1.0 x
   hi). For large compact particles (lower limit >= 30 nm) the dark fringe ring is wide and has gaps, so with a 1-px
   closing most cubes stay as small fragments (only ~9 of ~43 wanted cubes of one tile landed in the size window);
   the closing radius is therefore CLOSE_FRAC x lower size limit (0.3 x 40 nm = 12 nm; one tile, proxy F1 0.30 ->
   0.53-0.6, a single-seed estimate, not proven). Thin and small objects keep the 3 x 3 closing because a wider
   closing merges neighbours (checked offline on the same tiles: 6-9 nm closing lowered the rod proxy F1).
7. Sizing is blur aware.''')

# ---- constants
rep('''ROD_FRAC = 0.3 ''', '''SOLIDITY_MIN = 0.7         # outline path: filled outlines less convex than this are not single particles
CLOSE_FRAC = 0.3           # outline path, compact requests with lo >= CLOSE_MIN_LO_NM: closing radius = CLOSE_FRAC * lo
CLOSE_MIN_LO_NM = 30.0
ROD_HI_OUTLINE = 1.1       # outline path, rods: upper size window factor
ROD_FRAC = 0.3 ''')

# ---- outline detector: closing radius and solidity
rep('''def _detect_outline(img, pix):''', '''def _detect_outline(img, pix, close_nm=0.0):''')
rep('''    mask = ndi.binary_closing(mask, structure=np.ones((3, 3)), iterations=1)
    filled = ndi.binary_fill_holes(mask)''', '''    rad = close_nm / pix
    if rad <= 1.5:
        struct = np.ones((3, 3), dtype=bool)
    else:
        ri = int(round(rad))
        yy, xx = np.mgrid[-ri:ri + 1, -ri:ri + 1]
        struct = (yy ** 2 + xx ** 2) <= rad * rad
    mask = ndi.binary_closing(mask, structure=struct, iterations=1)
    filled = ndi.binary_fill_holes(mask)''')
rep('''                    "depth": 1e3, "filled": True})''', '''                    "depth": 1e3, "filled": True, "solidity": float(r.solidity)})''')

# ---- run: window factors and detection call
rep('''            lo_f, hi_f = (0.95, 1.3) if elong else (0.9, 1.15)''', '''            lo_f, hi_f = (0.95, ROD_HI_OUTLINE) if elong else (0.9, 1.15)''')
rep('''        log["lower_window_factor"] = lo_f''', '''        close_nm = CLOSE_FRAC * lo if (use_outline and not elong and lo >= CLOSE_MIN_LO_NM) else 0.0
        log["closing_nm"] = round(close_nm, 1)
        log["upper_window_factor"] = hi_f
        log["lower_window_factor"] = lo_f''')
rep('''                ds, s_px = _detect_outline(t["img"], pix), 0.0''', '''                ds, s_px = _detect_outline(t["img"], pix, close_nm), 0.0''')

# ---- solidity gate in the selection loop
rep('''            o["eqd"], o["asp"] = _size(o, pix, o["s_px"])
            dup = False''', '''            if o.get("filled") and o.get("solidity", 1.0) < SOLIDITY_MIN:
                n_ragged += 1
                continue
            o["eqd"], o["asp"] = _size(o, pix, o["s_px"])
            dup = False''')
rep('''        n_shallow = 0
        for o in dets:''', '''        n_shallow = 0
        n_ragged = 0
        for o in dets:''')
rep('''        log["n_shallow_dropped"] = n_shallow''', '''        log["n_shallow_dropped"] = n_shallow
        log["n_ragged_rejected"] = n_ragged
        log["solidity_min"] = SOLIDITY_MIN''')

# ---- defocus restore with readback (try 1 left seed 66 six nm away)
rep('''            if foc0 is not None:
                m.optics.focusing.tem.defocus = foc0
            stage.absolute_move(StagePosition(x=p_start.x, y=p_start.y))''', '''            if foc0 is not None:
                ftem = m.optics.focusing.tem
                ftem.defocus = foc0
                for _ in range(2):
                    err_nm = (float(ftem.defocus) - foc0) * 1e9
                    log["defocus_restore_residual_nm"] = round(err_nm, 3)
                    if abs(err_nm) < 0.2:
                        break
                    ftem.defocus = foc0 - err_nm * 1e-9
            stage.absolute_move(StagePosition(x=p_start.x, y=p_start.y))''')
open(DST, "w").write(s)
print("written", len(s))
