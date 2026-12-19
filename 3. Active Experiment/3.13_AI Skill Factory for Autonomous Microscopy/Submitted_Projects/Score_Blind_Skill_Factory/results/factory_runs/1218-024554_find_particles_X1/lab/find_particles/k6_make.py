"""k6: build try2/skill.py from try0/skill.py with string edits (merge radius in nm, docstring, returned value)."""
B = "<repo>/results/factory_runs/1218-024554_find_particles_X1/"
s = open(B + "loop5/find_particles/try0/skill.py").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old, s.count(old))
    s = s.replace(old, new)


rep("""- Tile placement. The stage travels""", """- Merging pieces of one particle versus separating neighbours (compact path). A weak light cube may show only
  pieces of its outline, which a coarse closing joins; the same closing also joins two NEIGHBOURING particles whose
  fringes lie close together, and such a merged blob is far too large (the size error of crowded cubes was the main
  loss on the 40-120 nm windows: nearest-neighbour distance of mis-sized cubes ~60 nm against ~100 nm for correctly
  sized ones). The joining radius is therefore a length in nm, COARSE_MERGE_NM, converted with the measured pixel
  size (not a pixel count): it must be about the width of the Fresnel fringe system (a few nm times 2) so that
  gaps inside one outline are closed but the gap between two particles is not. It was set on two development
  seeds (F1 0.49 -> 0.52) and is not derived from optics; on another instrument (defocus, pixel size) it should be
  re-scaled with the fringe growth e that the skill measures (about 2 e).
- Tile placement. The stage travels""")
rep("""ROD_MIN_PROJ_ASPECT = 2.0   # projected L / W of a rod candidate (a tilted rod looks shorter than it is)
""", """ROD_MIN_PROJ_ASPECT = 2.0   # projected L / W of a rod candidate (a tilted rod looks shorter than it is)
COARSE_MERGE_NM = 17.6      # closing radius that joins pieces of one outline (nm; ~2 e, see docstring); 6 px at 2.94 nm/px
""")
rep("""def _detect(x, px, k=3.0, close_fine=4, close_coarse=9, dark_au=-2.5, rod_asp=1.9):""",
    """def _detect(x, px, k=3.0, close_fine=4, close_coarse=None, dark_au=-2.5, rod_asp=1.9):""")
rep("""    pxn = px * 1e9
    s = ndi.gaussian_filter(x, 1.0)
    r = s - ndi.gaussian_filter(s, 12)""", """    pxn = px * 1e9
    if close_coarse is None:
        close_coarse = max(3, int(round(COARSE_MERGE_NM / pxn)))
    s = ndi.gaussian_filter(x, 1.0)
    r = s - ndi.gaussian_filter(s, 12)""")
rep("""           "rod_width_factor": ROD_WIDTH_FACTOR if rod_mode else None}""",
    """           "rod_width_factor": ROD_WIDTH_FACTOR if rod_mode else None,
           "coarse_merge_nm": COARSE_MERGE_NM, "coarse_merge_px": max(3, int(round(COARSE_MERGE_NM / pxn)))}""")
open(B + "loop5/find_particles/try2/skill.py", "w").write(s)
print("written", len(s))
