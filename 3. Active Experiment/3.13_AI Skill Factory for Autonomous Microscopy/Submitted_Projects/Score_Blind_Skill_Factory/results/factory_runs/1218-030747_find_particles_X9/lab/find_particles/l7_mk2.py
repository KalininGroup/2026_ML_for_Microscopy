"""Post-process try1/skill.py: docstring paragraph for the resolved-rod sizing."""
OUT = "results/factory_runs/1218-030747_find_particles_X9/loop5/find_particles/try1/skill.py"
s = open(OUT).read()
old = "* Lower size limit.  The measured diameter has a sub-pixel uncertainty"
assert old in s
new = '''* Resolved rods (new).  The 3-sigma area of a rod is a poor size: its width is only a few pixels and the dark core of a
  defocused rod is narrower than the rod, so d_eq comes out low and a margin (0.7 x lo) is needed, which admits the
  unwanted rods just below the wanted minimum (on a 40-120 nm rod request ~55 of ~85 returns were real rods of
  30-40 nm).  When the thinnest wanted rod, w_min = lo / (1.5 aspect_min)^(1/3), is at least RESOLVED_ROD_PIXELS (6)
  pixels wide (here 8 px for lo = 40 nm, 4 px for lo = 20 nm, so only the large-rod requests), each candidate is sized
  from its own profiles on the lightly smoothed flat-fielded image, sampled in the rod's axes: the full width at half
  depth across the rod (middle third of its length) and the half-depth length along it.  The projected thickness of a
  cylinder, 2 sqrt(R^2 - x^2), is half its maximum at |x| = 0.866 R, so W = FWHM / 0.866 (the same geometry as the
  compact-particle sizing); the length is the half-depth extent (constant thickness along the axis); one Fresnel
  fringe width sqrt(lambda dz) (computed from the wavelength and the working defocus, not fitted) is added to W because
  the dark core of an edge seen out of focus is narrower than the body by about that much.  d_eq = (1.5 W^2 L)^(1/3),
  limits lo .. hi + tol, and the measured aspect L / W must still be >= 0.8 x the wanted minimum.  (Checked offline on
  two development seeds against the truth, as a plausibility check only: L within 1 %, W + fringe within ~2 nm of the
  true width for 22-26 nm wide rods; no number in the skill was fitted to it.)  Thin rods (small / low-magnification
  requests) keep the area rule above.
''' + old
s = s.replace(old, new, 1)
open(OUT, "w").write(s)
print("docstring ok", len(s))
