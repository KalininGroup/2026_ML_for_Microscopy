"""Build loop3/try3/skill.py from try2 by exact string replacements (each must match once)."""
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
s = open(ROOT + "loop3/find_particles/try2/skill.py").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:60])
    s = s.replace(old, new)


# --- docstring: honest wording of the outline-detector paragraph and of item 7 ---------------------------------
rep("""   Offline on one recorded tile of a 10-30 nm compact request this gave F1 ~0.7 (the blob detector 0.45 on the whole
   box); on a thin-rod request of 10-30 nm only ~0.4, i.e. that request type is improved but probably not solved (open
   rod ends do not close; the filled area is then biased). These figures are from ground-truth replays on the twin and
   are not a guarantee on other samples or contrast conditions. Window slack is small (0.9 / 1.15 compact; 0.95 / 1.3
   rods) because area and moments are those of the filled outline.""",
    """   The closing element is a disc of ~4.4 nm radius (3 px at 1.47 nm/px, 2 px at 2.9 nm/px): it closes gaps in the
   fringe of about twice the fringe width, and is given in nm so that it follows the pixel size. Estimates from
   replays of recorded twin tiles (development only, not used at run time): compact 10-30 nm F1 ~0.7, thin rods of
   10-30 nm only ~0.4 (rod fringes are open and the fringes of 30-50 nm cubes break into rod-like strokes, so
   that request type is improved but probably not solved). These are not guarantees for other samples or contrast
   conditions. Window slack is small (0.9 / 1.15 compact; 0.95 / 1.3 rods) because area and moments are those of
   the filled outline.""")
rep("""7. Sizing is blur aware. A particle seen through a Gaussian of sigma s (the smoothing used for detection) has a
   half-depth contour whose size is ~ sqrt(D^2 + (1.65 s)^2) for small objects, so small compact objects are
   deconvolved in quadrature. Elongated objects (rods) are re-measured on a lightly smoothed (1 px) map inside their
   own detection region, because with the detection smoothing (up to 3 px) the width of a thin rod is not resolved.""",
    """7. Sizing (dark-blob path only; the outline path measures the filled outline directly, without a blur term).
   A particle seen through a Gaussian of sigma s (the smoothing used for detection) has a half-depth contour whose
   size is ~ sqrt(D^2 + (1.65 s)^2) for small objects, so small compact objects are deconvolved in quadrature.
   Elongated objects (rods) are re-measured on a lightly smoothed (1 px) map inside their own detection region,
   because with the detection smoothing (up to 3 px) the width of a thin rod is not resolved.""")
rep("""   by the known blur / projection bias of half-depth contours, and on the high side by 10 %. The low-side factor
   depends on how well the size is resolved: rods 0.85 x lower limit; compact objects of 25 nm and larger 0.95 (the
   area-based cube size has no blur term); compact objects below 25 nm 0.70, because their size comes from a
   quadrature subtraction of the detection blur (1.65 sigma, 5 nm at 1.5 nm/px) from an area diameter of the same
   order, so a one-pixel error moves the result by 15-25 % (estimate from an offline replay of two seeds of the twin,
   not a property that was proven; on another instrument re-derive it from the blur term printed in the report).""",
    """   by the blur / projection bias of half-depth contours (blob path: rods 0.85 x lower limit, 1.1 x upper limit;
   outline path: see item 6). The slack factors are estimates from replays of recorded twin tiles, not proven
   properties; on another instrument re-derive them from the sizes printed in the report.""")

# --- closing element in nm ----------------------------------------------------------------------------------
rep("""OUTLINE_SMOOTH_PX = 0.9    # outline detector: smoothing sigma (px)""",
    """OUTLINE_SMOOTH_PX = 0.9    # outline detector: smoothing sigma (px)
OUTLINE_CLOSE_NM = 4.4     # outline detector: radius of the closing disc (nm), about twice the fringe width""")
rep("""    mask = g < -OUTLINE_K * sig
    mask = ndi.binary_closing(mask, structure=np.ones((3, 3)), iterations=1)""",
    """    mask = g < -OUTLINE_K * sig
    rad = max(1, int(round(OUTLINE_CLOSE_NM / pix)))
    yy, xx = np.ogrid[-rad:rad + 1, -rad:rad + 1]
    mask = ndi.binary_closing(mask, structure=(xx * xx + yy * yy) <= rad * rad + 0.5, iterations=1)""")
open(ROOT + "loop3/find_particles/try3/skill.py", "w").write(s)
print("written", len(s))
