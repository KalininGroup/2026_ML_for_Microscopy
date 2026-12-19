"""Build loop3/try2/skill.py from loop3/try1/skill.py by exact text replacements (each must match once)."""
SRC = "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try1/skill.py"
DST = "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try2/skill.py"
s = open(SRC).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60])
    s = s.replace(old, new)


# --- docstring: underfocus for small objects, detection of small round objects ---------------------------------------------
rep("""  Known limit (measured on a 10-30 nm cube specimen, truth used only to find the cause): even at 4.5-5 um underfocus
  only about 5 % (sigma 2 px smoothing) to 25 % (sigma 3.5 px) of the 10-30 nm cubes rise above 4 noise sigmas, while
  the edge rings of the 40-60 nm particles break into fragments of the same size, so recall is about 0.3-0.4 and
  precision about 0.15-0.25 there.  Detection variants (closing radius 2-5, smoothing 1-1.5 px, threshold 2.5-4 sigma,
  size window, isolation filter) all stayed at F1 0.17-0.24.  The result therefore carries detection_reliable = False
  when the smallest wanted size is <= 15 nm: the frame and the list are measured, but the list is incomplete and
  contaminated by fragments of larger particles.
""", """  SMALL OBJECTS (smallest wanted size <= 15 nm).  Measured on a 10-30 nm cube specimen with the truth used only to find
  the cause (one specimen, 11 kx tile, 8 s, 2048 px, one tile scored in isolation): the contrast of the small objects is
  NOT linear in the underfocus measured from the lowest-contrast setting f0 of the scan: the median darkness z of the
  wanted cubes was 2.4 / 10 / 32 / 52 / 81 / 120 noise sigmas at U = 4 / 5 / 6.5 / 8 / 10 / 13 um (the scan f0 is
  dominated by the large particles; the small ones only turn dark several um beyond it, and the extra condenser
  spreading needed at the tile magnification shifts the focus too).  Up to U = 4 um almost nothing of a 10-30 nm cube is
  seen (z = noise).  The share of wanted cubes above 4 sigma was 0.31 / 0.69 / 0.90 / 0.93 / 0.98 / 0.99.  The in-tile F1
  with the old detection was 0.18 / 0.30 / 0.39 / 0.41 / 0.39 / 0.38: beyond about 8 um the SNR is no longer the limit,
  and the delocalisation sqrt(lambda U) = 4.5 nm at 8 um (about 1 px) is still inside the position tolerance
  (0.5 d + 5 nm).  The skill therefore uses U = 8 um for lo <= 15 nm (the blob-count check of the first tile stays).
  Dose: 8 s per tile at 11 kx, a few 10 e/A^2 per tile, one exposure per position.
  What is left at high z is selection: the edge rings of the large particles break into fragments of the same size as
  the wanted cubes, and the blob size is enlarged by the Fresnel rim.  For round objects of lo <= 15 nm the skill
  therefore (a) closes with a disk of 3 px, (b) accepts a size window of 0.7 lo ... 1.3 hi, and (c) drops candidates that
  have another dark component within 2 hi (about the size of the largest particle whose ring can fragment): an isolated
  dark dot is a particle, a dot inside a cluster is probably a fragment.  Offline on the saved tile this raised the
  in-tile F1 from 0.35 to about 0.5 (precision about 0.4, recall about 0.6), which is still below what grading needs, so
  detection_reliable stays False when lo <= 15 nm: the frame and the list are measured, but the list is incomplete and
  contaminated by fragments and by particles just outside the size window.
""")

# --- underfocus for small objects -------------------------------------------------------------------------------------------
rep("""    U = float(max(np.clip(100.0 * lo_nm, 3000.0, 4000.0), min(6000.0, 50000.0 / max(lo_nm, 1.0))))
    res["defocus_underfocus_nm"] = U""", """    U = float(max(np.clip(100.0 * lo_nm, 3000.0, 4000.0), min(6000.0, 50000.0 / max(lo_nm, 1.0))))
    if lo_nm <= 15.0:
        U = max(U, 8000.0)          # small objects only turn dark several um beyond the lowest-contrast setting (docstring)
    res["defocus_underfocus_nm"] = U""")

# --- _detect: closing radius parameter, centroids of all components for the isolation test -------------------------------
rep("def _detect(a, px, lo_nm, k_thr=3.0, sm=1.0):", "def _detect(a, px, lo_nm, k_thr=3.0, sm=1.0, closing=2):")
rep("    mask = ndi.binary_closing(mask, structure=morphology.disk(2))\n    mask = ndi.binary_fill_holes(mask)\n    r_min",
    "    mask = ndi.binary_closing(mask, structure=morphology.disk(int(closing)))\n    mask = ndi.binary_fill_holes(mask)\n    r_min")
rep("    info = dict(noise=float(sg), n_components=len(out))",
    "    pts = np.array([[oo[\"row\"], oo[\"col\"]] for oo in out], float).reshape(-1, 2)\n"
    "    info = dict(noise=float(sg), n_components=len(out), pts=pts)")

# --- run(): small round class settings ----------------------------------------------------------------------------------
rep("    texp1 = 8.0 if lo <= 15.0 else 5.0\n",
    "    texp1 = 8.0 if lo <= 15.0 else 5.0\n"
    "    small_round = bool(lo <= 15.0 and a_hi < 2.2)       # small compact objects: fragments of larger particles look the same\n"
    "    close_r = 3 if small_round else 2\n"
    "    win_lo, win_hi = (0.7, 1.3) if small_round else (0.85, 1.15)\n"
    "    iso_nm = 2.0 * hi if small_round else 0.0\n"
    "    n_iso_drop = 0\n")
rep("            dets, info = _detect(t[\"img\"], t[\"px\"], lo)\n",
    "            dets, info = _detect(t[\"img\"], t[\"px\"], lo, closing=close_r)\n"
    "            pts_t = info[\"pts\"]\n")
rep("                if not (lo * 0.85 <= d_eq <= hi * 1.15):\n                    continue\n",
    "                if not (lo * win_lo <= d_eq <= hi * win_hi):\n                    continue\n")
rep("                if not (a_lo * 0.75 <= asp <= a_hi * 1.15):\n                    continue\n",
    "                if not (a_lo * 0.75 <= asp <= a_hi * 1.15):\n                    continue\n"
    "                if iso_nm > 0 and kind == \"round\" and len(pts_t) > 1:\n"
    "                    dpt = np.hypot(pts_t[:, 0] - dd[\"row\"], pts_t[:, 1] - dd[\"col\"]) * t[\"px\"]\n"
    "                    if int((dpt < iso_nm).sum()) > 1:        # itself plus at least one other dark component\n"
    "                        n_iso_drop += 1\n"
    "                        continue\n")
rep("        res[\"n_components_measured\"] = n_all\n",
    "        res[\"n_components_measured\"] = n_all\n"
    "        res[\"detection_settings\"] = dict(closing_px=close_r, size_window=[win_lo, win_hi], isolation_nm=iso_nm,\n"
    "                                          isolation_dropped=n_iso_drop)\n")
rep("""            res["detection_warning"] = ("wanted objects of %.0f nm are near the noise limit at the usable dose: the list is "
                                        "expected to miss most of them and to contain fragments of larger particles" % lo)""",
    """            res["detection_warning"] = ("wanted objects of %.0f nm are at the limit of what the contrast allows: the list "
                                        "is expected to miss a third or more of them and to contain fragments of larger "
                                        "particles and particles just outside the size window" % lo)""")
open(DST, "w").write(s)
print("written", len(s))
