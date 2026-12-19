import sys
BASE = "results/factory_runs/1218-030747_find_particles_X9/loop4/find_particles/try0/skill.py"
OUT = "results/factory_runs/1218-030747_find_particles_X9/loop4/find_particles/try1/skill.py"
s = open(BASE).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) >= 1, old[:60]
    s = s.replace(old, new, count)


# ---- docstring additions
rep("""* Duplicates between overlapping tiles are removed""",
    """* Rods (wanted aspect >= 2): two measured-in-image corrections of the plain thresholded-area size.
  (1) Container rule.  A crystal several times larger than the wanted rods has a Fresnel outline that, under defocus,
  breaks into thin dark segments; each segment is elongated and has a rod-like size, but it is part of a compact
  object, not a particle.  The fringe-energy outline detector (see below, run here on the whole flat-fielded tile with
  the smallest wanted size as its scale, compact regions only) gives those objects; a needle whose centre lies inside a
  compact outline region whose diameter is more than 1.5 x the needle length is dropped.  A wanted rod stands on its
  own.  The number dropped is in the log.  (In an earlier try this rule removed ~48 % of the needle blobs of a 10-30 nm
  rod request; the dropped set was ~94 % false when checked against the truth on a development seed.)
  (2) Size scale.  The area of a 1-4 px wide region thresholded at the detection level, converted with the cylinder
  volume d_eq = (1.5 w^2 L)^(1/3), is not the true equivalent diameter: the projected thickness of a cylinder falls to
  zero at its edges, and blur and thresholding eat into thin rods, so the measured d_eq is smaller than the true one
  (a development check against the truth gave a ratio 0.8-0.9 with ~2 nm scatter; ROD_SIZE_SCALE is that judgement
  value, it is not measured inside the run).  Both limits of the wanted range are therefore multiplied by the same
  scale (instead of relaxing only the lower limit by 0.7 and leaving the upper limit at hi, which admitted real rods
  up to ~1.3 hi and, at the lower end, real rods down to ~0.8 lo).
* Duplicates between overlapping tiles are removed""")

# ---- constants and container function
rep("""EDGE_MIN_PIXELS = 10.0 """,
    """NEEDLE_CONTAINER_FACTOR = 1.5   # a needle inside a compact outline region larger than this x its length is a crystal edge
ROD_SIZE_SCALE = 0.85           # judgement value: measured (thresholded-area) rod d_eq / true d_eq, see the docstring
EDGE_MIN_PIXELS = 10.0 """)

rep("""def _detect(d, px, lo, hi, asp, stats, flat=None):""",
    '''def _drop_needles_in_big_objects(dets, fl, px, lo):
    """Remove needle detections (cx, cy, deq, ae, edge; ae = length / mean width) whose centre lies inside a compact
    fringe-outline region that is much larger than the needle itself (part of a larger crystal, not a rod).  The
    outline is smoothed at the scale of the smallest wanted size (a larger scale would merge neighbouring crystals
    into one huge 'container' that swallows genuine large rods).  Returns (kept, number_dropped)."""
    big = _edge_blobs(fl[0], fl[1], px, lo, el_max=2.5)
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

# ---- size window of rods
rep("""                # a rod is thresholded at the detection level k (above half of its depth for weak ones) and its
                # width is only 1-3 pixels, so its area-derived diameter is under-estimated: the lower limit is
                # relaxed by a fixed margin (0.7), a judgement value that is not a measured quantity
                lo_eff = 0.7 * lo
""",
    """                # a rod is thresholded at the detection level k and its width is only 1-4 pixels, so its
                # area-derived diameter is smaller than the true one by a roughly constant factor (judgement value
                # ROD_SIZE_SCALE, not measured in the run): both limits of the wanted range are scaled by it
                lo_eff = ROD_SIZE_SCALE * lo
                hi_eff = ROD_SIZE_SCALE * hi + tol
""")
rep("""                lo_eff = lo + tol            # inward by one sub-pixel tolerance (see the docstring)
            if deq < lo_eff or deq > hi + tol:""",
    """                lo_eff = lo + tol            # inward by one sub-pixel tolerance (see the docstring)
                hi_eff = hi + tol
            if deq < lo_eff or deq > hi_eff:""")

# ---- call the container rule per tile
rep("""            tile_dark.append(_detect(t["img"], t["px"], lo, hi, asp, stats, flat=fl))
""",
    """            dk = _detect(t["img"], t["px"], lo, hi, asp, stats, flat=fl)
            if asp[0] >= 2.0 and dk:
                n_needles_before += len(dk)
                dk, n_drop = _drop_needles_in_big_objects(dk, fl, t["px"], lo)
                n_needles_dropped += n_drop
            tile_dark.append(dk)
""")
rep("""        tile_dark, tile_edge = [], []
""", """        tile_dark, tile_edge = [], []
        n_needles_before, n_needles_dropped = 0, 0
""")
rep("""        log["detections_per_tile"] = per_tile
""", """        log["detections_per_tile"] = per_tile
        log["needles_before_container_rule"] = n_needles_before
        log["needles_dropped_inside_larger_objects"] = n_needles_dropped
        log["rod_size_scale"] = ROD_SIZE_SCALE if asp[0] >= 2.0 else None
""")
open(OUT, "w").write(s)
print("written", len(s.splitlines()))
