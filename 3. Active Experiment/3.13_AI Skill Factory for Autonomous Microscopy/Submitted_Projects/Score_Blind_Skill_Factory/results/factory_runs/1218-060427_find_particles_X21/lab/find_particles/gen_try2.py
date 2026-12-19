"""Build try2/skill.py from try1/skill.py by exact string replacements (each must match exactly once)."""
BASE = "<repo>/results/factory_runs/1218-060427_find_particles_X21/loop1/find_particles"
src = open(BASE + "/try1/skill.py").read()


def rep(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:60])
    src = src.replace(old, new)


# 1) docstring: compact blob rule
rep("""  * compact blob: a filled square (rectangle fill >= 0.9) is a cube of side sqrt(area), D = (6/pi)^(1/3) side;
    otherwise a sphere, D = sqrt(4 area / pi). The two are told apart only by the rectangle fill ratio, which is
    unreliable for a blob of a few pixels (then the sphere formula is used).
""", """  * compact blob: a filled rectangle-like blob (rectangle fill >= CUBE_FILL = 0.75 and >= CUBE_MIN_PX = 5 px wide) is
    measured as a cube of side sqrt(area), D = (6/pi)^(1/3) side = 1.2407 side; otherwise as a sphere,
    D = sqrt(4 area / pi) (= 1.128 side for a square silhouette, i.e. 9 % below the volume-equivalent diameter of a
    cube). A square has fill 1 and a disk 0.785, and pixelation / noise lower the fill of small squares, so the two
    cannot be told apart cleanly for a blob of a few pixels; the threshold is a compromise. Reason for lowering it
    from 0.9 / 6 px: the old 0.9 rule fired for only 0-5 of ~2500 blobs per run, so every cube was measured with the
    sphere formula, and the dark-mask silhouette lies about one pixel inside the true edge (the dark fringe is inside
    the edge), both of which make compact bodies look too small and push true cubes below the lower size limit
    (where the population is densest). The threshold was chosen on saved tiles of five compact seeds (40-120 nm and
    20-60 nm queries; margin to F1 = 0.6 rose by 1.6-4.6 matches on every one, and on a held-out sixth seed by 3.1),
    so it is a tuned number; it leaves the rod rule (aspect >= 1.8) untouched.
""")
# 2) docstring: correct stage travel range (measured over 192 pure-axis moves: 0.405 - 1.167)
rep("from the registered tiles: 55-115 % of the commanded step, mean about 85 %;",
    "from the registered tiles: 40-120 % of the commanded step (0.405-1.167 in 192 moves), mean about 85 %;")
# 3) code
rep("""    if fill >= 0.9 and npx_w >= 6.0:
        return CUBE_D_OVER_SIDE * math.sqrt(area), a, "cube\"""", """    if fill >= CUBE_FILL and npx_w >= CUBE_MIN_PX:
        return CUBE_D_OVER_SIDE * math.sqrt(area), a, "cube\"""")
rep("""ROD_FILL = 0.55 """, """CUBE_FILL = 0.75                                      # rectangle fill above which a compact blob is measured as a cube
CUBE_MIN_PX = 5.0                                     # ... if it is at least this many pixels wide
ROD_FILL = 0.55 """)
open(BASE + "/try2/skill.py", "w").write(src)
print("written", len(src))
