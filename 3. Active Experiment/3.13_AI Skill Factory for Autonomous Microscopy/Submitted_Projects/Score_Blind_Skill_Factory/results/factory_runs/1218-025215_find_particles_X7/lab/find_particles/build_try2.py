"""Build loop4/try2/skill.py from loop4/try0/skill.py with string replacements (each must match exactly once)."""
import sys
B = "results/factory_runs/1218-025215_find_particles_X7/"
src = open(B + "loop4/find_particles/try0/skill.py").read()
ROUND = sys.argv[1] if len(sys.argv) > 1 else "False"


def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:60])
    return s.replace(old, new)


# ---- docstring: new status block in front -----------------------------------------------------------------------
head_old = '''"""find_particles: list the powder particles of a wanted size and aspect ratio within +-3 um of the start view.

Status of this version (loop 3 try 3): the scored behaviour is IDENTICAL to loop 3 try 2 (USE_EXTENT_SIZE = False).'''
head_new = '''"""find_particles: list the powder particles of a wanted size and aspect ratio within +-3 um of the start view.

Change in this version (loop 4 try 2): support-film edges (rims of the holes) no longer produce particle candidates.
- Cause (physical; ground truth was used only offline to find it, the skill does not use it): the specimen is a thin
  support film with round holes 1-2.4 um across. A hole is ~0.2 % brighter than the film (large-scale step, measured:
  step ~6 x the noise of a 48 nm smoothed image), and its edge carries a thin dark line of film thickness steps and
  Fresnel fringes. The matched filter finds a chain of dark "particles" along every edge, and a long thin dark line
  also passes the rod test (aspect >= 3) with a rod-like volume. On the rod task of seed 257 about 150 of the 382
  returned positions lay on hole edges and only 5-8 of them matched a wanted rod (a normal match rate is 38 %),
  i.e. ~40 % of the list was false and nothing was wanted there. (Earlier attempts masked every large-scale
  brightness step plus dropped weak peaks; that covered 13 % of the frame and removed real cubes, so it was dropped.
  This version only uses long, connected, narrow edge structures.)
- Procedure (`_rim_distance`, per tile, image only): smooth the tile with sigma = 48 nm, take the gradient magnitude
  g, threshold at RIM_K x the median of g of that tile (the median is the local texture / shot-noise level, a Rayleigh
  scale: 3.5 x median = ~4 sigma of the gradient noise, so the threshold follows the dose and the specimen), keep
  only connected structures whose skeleton is longer than 800 nm (a hole edge is micrometres long; a particle, a
  rod <= 0.7 um or a cluster is compact), and drop candidates closer than RIM_LIM_NM to such a structure. Without a
  hole in the tile the mask is empty. It is applied to the rod (needle) path; for round particles it is switched by
  RIM_ROUND (see the return value `rim_applied`). The fraction of the tile masked and the number of dropped
  candidates are reported (`rim_mask_fraction`, `n_rim_dropped`).
- Cost of a wrong veto: a wanted particle sitting exactly on a hole edge is lost (5-8 of ~140 matches on seed 257, 4 %).
- Everything else (calibration, tiling, registration, detection, size / aspect selection) is unchanged.

Status of the previous version (loop 3 try 3): the scored behaviour is IDENTICAL to loop 3 try 2 (USE_EXTENT_SIZE = False).'''
src = rep(src, head_old, head_new)

# ---- imports and constants --------------------------------------------------------------------------------------
src = rep(src, "from skimage import feature, measure, transform\n", "from skimage import feature, measure, morphology, transform\n")
src = rep(src, "AXIS_STEP_FRAC = 0.25       # single-axis calibration step as a fraction of the field of view\n",
          "AXIS_STEP_FRAC = 0.25       # single-axis calibration step as a fraction of the field of view\n"
          "RIM_SIGMA_NM = 48.0         # smoothing of the large-scale brightness for the support-edge (hole rim) finder\n"
          "RIM_K = 3.5                 # edge pixels: gradient > RIM_K x median gradient of the tile (~4 sigma of its noise)\n"
          "RIM_LEN_NM = 800.0          # an edge is a connected structure with a skeleton at least this long\n"
          "RIM_LIM_NM = 30.0           # candidates closer than this to an edge structure are dropped\n"
          "RIM_ROUND = %s          # also apply the edge veto to round-particle tasks\n" % ROUND)

# ---- the rim finder ---------------------------------------------------------------------------------------------
fn_anchor = '''def _reg_image(img):'''
fn_new = '''def _rim_distance(img, px_nm):
    """Distance (nm) of every pixel to the nearest support-film edge (hole rim) of one tile; also the masked fraction.
    Edge = long connected structure of the gradient magnitude of the 48 nm smoothed image (see the docstring)."""
    s = ndi.gaussian_filter(np.asarray(img, dtype=float), RIM_SIGMA_NM / px_nm, mode="nearest")
    s = s / max(float(s.mean()), 1e-9)
    gy, gx = np.gradient(s)
    g = np.hypot(gx, gy)
    g[:5, :] = 0.0
    g[-5:, :] = 0.0
    g[:, :5] = 0.0
    g[:, -5:] = 0.0
    base = float(np.median(g[5:-5, 5:-5])) + 1e-15
    lab, n = ndi.label(g > RIM_K * base, structure=np.ones((3, 3), dtype=bool))
    out = np.zeros(g.shape, dtype=bool)
    len_px = RIM_LEN_NM / px_nm
    if n > 0:
        counts = np.bincount(lab.ravel(), minlength=n + 1)
        boxes = ndi.find_objects(lab)
        for li in range(1, n + 1):
            if counts[li] < len_px or boxes[li - 1] is None:       # the skeleton cannot be longer than the pixel count
                continue
            comp = lab[boxes[li - 1]] == li
            if float(morphology.skeletonize(comp).sum()) >= len_px:
                out[boxes[li - 1]] |= comp
    if not out.any():
        return np.full(g.shape, 1e9), 0.0
    return ndi.distance_transform_edt(~out) * px_nm, float(out.mean())


def _reg_image(img):'''
src = rep(src, fn_anchor, fn_new)

# ---- use in step 5 ----------------------------------------------------------------------------------------------
old5 = '''    cand = []
    n_raw = 0
    for t in tiles:
        dets, sig, npk = _detect(t["raw"], pxw, lo, hi, bool(USE_EXTENT_SIZE and not needles))
        n_raw += npk
        t["sigma"] = sig
        for d in dets:
            if d["edge"]:
                continue
'''
new5 = '''    cand = []
    n_raw = 0
    use_rim = bool(needles or RIM_ROUND)
    n_rim = 0
    rim_fr = []
    for t in tiles:
        dets, sig, npk = _detect(t["raw"], pxw, lo, hi, bool(USE_EXTENT_SIZE and not needles))
        n_raw += npk
        t["sigma"] = sig
        rim_d = None
        if use_rim:
            try:
                rim_d, fr = _rim_distance(t["raw"], pxw)
                rim_fr.append(float(fr))
            except Exception as ex:                          # never stop: no veto for this tile, say so
                info["rim_error"] = repr(ex)
                rim_d = None
        for d in dets:
            if d["edge"]:
                continue
            if rim_d is not None:
                rr_i = int(np.clip(round(d["row"]), 0, nt - 1))
                cc_i = int(np.clip(round(d["col"]), 0, nt - 1))
                if rim_d[rr_i, cc_i] <= RIM_LIM_NM:
                    n_rim += 1
                    continue
'''
src = rep(src, old5, new5)
old6 = '''    info["n_raw_peaks"] = n_raw
    kept = _merge_views(cand, pxw, needles)'''
new6 = '''    info["n_raw_peaks"] = n_raw
    info["rim_applied"] = use_rim
    info["n_rim_dropped"] = int(n_rim)
    info["rim_mask_fraction"] = rim_fr
    kept = _merge_views(cand, pxw, needles)'''
src = rep(src, old6, new6)
open(B + "loop4/find_particles/try2/skill.py", "w").write(src)
print("written", len(src))
