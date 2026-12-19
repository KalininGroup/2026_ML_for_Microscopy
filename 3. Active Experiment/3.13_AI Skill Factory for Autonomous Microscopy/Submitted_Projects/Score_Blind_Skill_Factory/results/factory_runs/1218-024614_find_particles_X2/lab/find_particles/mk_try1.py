"""Build loop4/try1/skill.py from the Loop 3 try2 skill with a consistent size-model docstring and a 0.5 px slack."""
SRC = 'results/factory_runs/1218-024614_find_particles_X2/loop3/find_particles/try2/skill.py'
DST = 'results/factory_runs/1218-024614_find_particles_X2/loop4/find_particles/try1/skill.py'
s = open(SRC).read()

# 1. docstring: size paragraph (from "- Sizes:" up to "- Positions =")
a = s.index('- Sizes: the fringe mask')
b = s.index('- Positions = start readback')
new_sizes = '''- Sizes: the thresholded fringe mask is larger than the particle. The edge signal of a particle under strong defocus
  is a band (bright + dark fringe) whose thickness t is MEASURED from the images: for every hole-filled body with an
  unlit interior (a ring) t = (edge-signal area) / (perimeter); the median over all ring-like bodies of all tiles is
  the population value t_nm (returned). Model assumption (geometry, stated here, not fitted): the mask boundary lies
  one band thickness t OUTSIDE the true edge, i.e. t per side and 2 t per linear dimension. On stored tiles with known
  particle sizes the model gives mask - 2 t within a few nm of the true size for cubes of 25-65 nm (the old multiplicative
  factor 0.72 was 13 % too large at 25 nm and 15 % too small at 65 nm, which is what an additive band predicts);
  t itself is re-measured on every run and follows the defocus / voltage / camera. Rods: the second-moment lengths of a
  uniform strip are 1.155 x its true extents, so width = W/1.155 - 2 t, length = L/1.155 - 2 t, volume-equivalent
  diameter of a cylinder (1.5 w^2 l)^(1/3). Compact bodies: area-equivalent diameter dA - 2 t, converted to the
  volume-equivalent diameter by the geometric factor 1.05 (1.10 for a cube, 1.00 for a sphere, (6/pi)^(1/3) and 1;
  the shape cannot be told from a thresholded mask, so the mid value is used and the error stays inside the wide
  size windows). The mask dimensions are only known to a fraction of a pixel (edge of a thresholded mask, SLACK_PX =
  0.5 px), and size is a cubic / quadratic function of them, so each object gets an uncertainty interval of size and
  aspect (all dimensions moved by +-SLACK_PX pixels, in nm from the measured pixel size). An object is returned when
  this interval overlaps the wanted window. A wider slack (1 px) added more wrong than right objects where the size
  distribution is steep (large rods), so it is kept at half a pixel. If t cannot be measured (no ring-like body) the
  result carries size_model_measured=False and the uncorrected mask is used (flagged, not hidden). The compact /
  elongated split is a geometric rule: mask moment ratio L/W above ROD_ASP. Hole edges of the support (long lines,
  > L_MAX_NM) are dropped. All morphological lengths are given in nm and converted with the measured pixel size.
'''
s = s[:a] + new_sizes + s[b:]

# 2. constants
s = s.replace("L_MAX_NM = 300.0 ", "SLACK_PX = 0.5         # one-sided uncertainty of every thresholded mask dimension, in pixels\nL_MAX_NM = 300.0 ", 1)
assert 'SLACK_PX = 0.5' in s

# 3. _classify
a = s.index('def _classify(')
b = s.index('def _disk(')
new_cls = '''def _classify(dA, L, W, dark, t_nm, measured, pxn):
    """(eqd, aspect, eqd_lo, eqd_hi, aspect_lo, aspect_hi) from the mask dimensions minus the measured band thickness
    (t per side, 2 t per dimension), or None (not a particle). eqd = volume-equivalent diameter (nm); the _lo/_hi values
    are the same quantities with every mask dimension moved by +-SLACK_PX pixels. See the module docstring."""
    if L > L_MAX_NM:
        return None
    t = 2.0 * t_nm if measured else 0.0
    sl = SLACK_PX * pxn
    asp = L / max(W, 1e-6)
    if asp > ROD_ASP:
        def rod(dd):
            w = max(W / 1.155 - t + dd, 2.0)
            ell = max(L / 1.155 - t + dd, w)
            return (1.5 * w * w * ell) ** (1.0 / 3.0), ell / w
        e0, a0 = rod(0.0)
        e1, a1 = rod(-sl)
        e2, a2 = rod(sl)
        w0 = max(W / 1.155 - t, 2.0)
        l0 = max(L / 1.155 - t, w0)
        a_lo = max(l0 - sl, 1.0) / (w0 + sl)
        a_hi = (l0 + sl) / max(w0 - sl, 2.0)
        return e0, a0, min(e1, e2), max(e1, e2), min(a_lo, a0), max(a_hi, a0)
    d2 = max(dA - t, 2.0)
    return 1.05 * d2, 1.0, 1.05 * max(d2 - sl, 2.0), 1.05 * (d2 + sl), 1.0, 1.0


'''
s = s[:a] + new_cls + s[b:]

# 4. result descriptor
old = '''    res["size_model"] = ("mask minus 2 x measured edge-doublet thickness, accepted when the +-1 px interval overlaps "
                         "the window (see docstring), K_SIGMA=%.1f" % K_SIGMA)'''
assert old in s
s = s.replace(old, '''    res["size_model"] = ("mask minus 2 x measured edge-band thickness (t per side), accepted when the +-%.1f px interval "
                         "overlaps the window (see docstring), K_SIGMA=%.1f" % (SLACK_PX, K_SIGMA))
    res["defocus_applied_um"] = defocus_um''')
open(DST, 'w').write(s)
print('written', len(s))
