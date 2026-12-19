"""Build try2/skill.py from loop3/try1/skill.py with the needle-container rule."""
SRC = "results/factory_runs/1218-030747_find_particles_X9/loop3/find_particles/try1/skill.py"
DST = "results/factory_runs/1218-030747_find_particles_X9/loop3/find_particles/try2/skill.py"
s = open(SRC).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60])
    s = s.replace(old, new)


rep("* Duplicates between overlapping tiles are removed",
    "* Rods are not parts of larger crystals.  Under defocus a large thin crystal (a cube of 40-100 nm) shows a dark\n"
    "  fringe outline that the needle search breaks into short, thin, dark segments: each one has the width and the\n"
    "  length of a wanted rod and is returned as one (on a 10-30 nm rod request seen on the twin, ~2/3 of the returns were\n"
    "  such segments of larger cubes; the rods themselves are only visible by their Fresnel contrast, so imaging at the\n"
    "  contrast-minimum focus does not remove them: at the Gaussian focus 1 of 52 wanted rods was found).  A wanted rod\n"
    "  stands alone, so a needle whose centre lies inside a compact (ellipse axis ratio <= 2.5) filled fringe-outline\n"
    "  region of the same tile that is clearly larger than the needle (region diameter > 1.5 x the needle length) is\n"
    "  dropped.  The outline regions are made by the same band-pass / fringe-energy detector as below, evaluated with\n"
    "  the largest wanted size.  The 1.5 is a judgement value: a rod's own outline region is only a few pixels (fringe\n"
    "  width + smoothing) larger than the rod, a larger crystal's is several times larger; a sweep over 1.0-2.0 on one\n"
    "  stored through-focus image (truth used for the check only) gave a plateau of F1 ~0.6-0.68 for 1.5-2.0 against\n"
    "  0.54 without the rule, and a lower factor loses true rods.  The number of dropped needles is in the log.\n"
    "* Duplicates between overlapping tiles are removed")

rep('''EDGE_MIN_PIXELS = 10.0''',
    '''NEEDLE_CONTAINER_FACTOR = 1.5   # a needle inside a compact outline region larger than this x its length is a crystal edge
EDGE_MIN_PIXELS = 10.0''')

rep('''def _detect(d, px, lo, hi, asp, stats, flat=None):''',
    '''def _drop_needles_in_big_objects(dets, fl, px, hi):
    """Remove needle detections (cx, cy, deq, ae, edge; ae = length / mean width) whose centre lies inside a compact
    fringe-outline region that is much larger than the needle itself (part of a larger crystal, not a rod).
    Returns (kept, number_dropped)."""
    big = _edge_blobs(fl[0], fl[1], px, hi, el_max=2.5)
    if not big or not dets:
        return dets, 0
    keep = []
    for f in dets:
        length = f[2] * (f[3] ** 2 / 1.5) ** (1.0 / 3.0)        # from deq = (1.5 w^2 L)^(1/3) and L / w = ae
        inside = False
        for (bx, by, bd, _, _) in big:
            if bd > NEEDLE_CONTAINER_FACTOR * length and math.hypot(f[0] - bx, f[1] - by) * px < 0.5 * bd:
                inside = True
                break
        if not inside:
            keep.append(f)
    return keep, len(dets) - len(keep)


def _detect(d, px, lo, hi, asp, stats, flat=None):''')

rep('''        tile_dark, tile_edge = [], []
''', '''        tile_dark, tile_edge = [], []
        n_needles_before, n_needles_dropped = 0, 0
''')

rep('''            tile_dark.append(_detect(t["img"], t["px"], lo, hi, asp, stats, flat=fl))
''', '''            dk = _detect(t["img"], t["px"], lo, hi, asp, stats, flat=fl)
            if asp[0] >= 2.0 and dk:
                n_needles_before += len(dk)
                dk, n_drop = _drop_needles_in_big_objects(dk, fl, t["px"], hi)
                n_needles_dropped += n_drop
            tile_dark.append(dk)
''')

rep('''        log["detections_per_tile"] = per_tile
''', '''        log["detections_per_tile"] = per_tile
        log["needles_before_container_rule"] = n_needles_before
        log["needles_dropped_inside_larger_objects"] = n_needles_dropped
''')
open(DST, "w").write(s)
print("written", len(s))
