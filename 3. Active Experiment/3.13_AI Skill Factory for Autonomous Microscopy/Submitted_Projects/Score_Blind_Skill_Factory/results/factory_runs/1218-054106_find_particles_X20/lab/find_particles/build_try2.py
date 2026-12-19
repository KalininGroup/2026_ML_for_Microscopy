"""Build try2/skill.py = try1 head (try0 + measured rod-aspect length restoration) + fill tiles for the box coverage."""
R = "<repo>/results/factory_runs/1218-054106_find_particles_X20/"
s = open(R + "loop1/find_particles/try1/skill.py").read()
head = s[:s.index("def run(")]
tail = open(R + "lab/find_particles/tail_try2.txt").read()


def rep(txt, old, new):
    assert txt.count(old) == 1, (txt.count(old), old)
    return txt.replace(old, new)


head = rep(head, "measured 65-105 %, different", "measured 55-115 %, different")
head = rep(head, "outer tiles' edges beyond +-3 um down to a travel of ~70 %; the covered fraction of the box is returned.",
           "outer tiles' edges beyond +-3 um down to a travel of ~70 %; the covered fraction of the box is returned.\n"
           "  Fill tiles (new): at a travel below ~70 % (seen down to 55 %) a strip of the box edge is not imaged (coverage\n"
           "  0.89-0.94 on 4 of 12 seeds, i.e. 2-5 of ~40 wanted rods of the thin 40-120 nm query lost, which costs 0.03-0.06\n"
           "  in F1 where the pass line is 0.6). After the raster is registered, if the covered fraction of the box is below\n"
           "  COVER_TARGET (0.97), up to MAX_FILL_TILES extra tiles are taken. The tile centre is searched on a grid of\n"
           "  candidates for the largest number of still uncovered cells of the box, with FILL_MARGIN_NM of the tile edge to\n"
           "  spare on every side (the travel error of the move cannot be predicted, +-25 % of the move); the commanded\n"
           "  position is the commanded position of the nearest registered tile plus the wanted displacement divided by the\n"
           "  median travel ratio measured on the raster for that axis (a first-order guess, not a correction of the\n"
           "  raster). The tile is registered against its 4 nearest tiles like the others. If it does not register or does\n"
           "  not raise the coverage by 0.3 %, no further tile is taken. Each tile costs one image (~1.3 s on the twin).")
head = rep(head, "image drift (< 0.3 nm in the ~30 s of a run", "image drift (~0.3 nm at most in the ~30 s of a run")
head = rep(head, "STEP_FRACTION = 0.72                                  # tile step / field of view (28 % overlap; the stage travels 70-105 %)",
           "STEP_FRACTION = 0.72                                  # tile step / field of view (28 % overlap; the stage travels 55-115 %)")
head = rep(head, "TARGET_COUNTS = 20000.0 ",
           "COVER_TARGET = 0.97                                   # fill tiles are taken while the covered fraction of the box is below this\n"
           "MAX_FILL_TILES = 2                                    # at most this many extra tiles (each is one more image)\n"
           "FILL_MARGIN_NM = 250.0                                # a fill tile must cover its cells with this much of its edge to spare\n"
           "COV_GRID_N = 61                                       # cells per side of the coverage grid over the box\n"
           "MAX_CMD_NM = 4500.0                                   # no commanded stage offset from the start beyond this (raster reaches 4330)\n"
           "TARGET_COUNTS = 20000.0 ")
open(R + "loop1/find_particles/try2/skill.py", "w").write(head + tail)
print("written", len((head + tail).splitlines()), "lines")
