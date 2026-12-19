"""Create loop4/try2/skill.py from loop4/try1/skill.py with textual edits (so the file exists early)."""
import re
SRC = 'results/factory_runs/1218-024614_find_particles_X2/loop4/find_particles/try1/skill.py'
DST = 'results/factory_runs/1218-024614_find_particles_X2/loop4/find_particles/try2/skill.py'
s = open(SRC).read()

# 1. slack 0.5 px -> 1.0 px
s = s.replace("SLACK_PX = 0.5         # one-sided uncertainty of every thresholded mask dimension, in pixels",
              "SLACK_PX = 1.0         # one-sided uncertainty of every thresholded mask dimension, in pixels (a mask edge is\n"
              "                       # known to about one pixel: threshold crossing + smoothing + closing)")
s = s.replace("(all dimensions moved by +-SLACK_PX pixels, in nm from the measured pixel size). An object is returned when\n"
              "  this interval overlaps the wanted window. A wider slack (1 px) added more wrong than right objects where the size\n"
              "  distribution is steep (large rods), so it is kept at half a pixel.",
              "(all dimensions moved by +-SLACK_PX = 1 pixel, in nm from the measured pixel size). An object is returned when\n"
              "  this interval overlaps the wanted window. Decision rule: adding one borderline object with hit probability p\n"
              "  raises F1 only if p > F1/2 (about 0.3), and a one-pixel edge error moves a 20-40 nm object by 10-25 % in size,\n"
              "  so objects within one pixel of the window edge are returned; where the size distribution falls steeply\n"
              "  (large rods) this admits some wrong objects, which is the price of not losing the right ones.")
s = s.replace("(see docstring), K_SIGMA=%.1f", "(see docstring), K_SIGMA=%.1f")
open(DST, 'w').write(s)
print('written', len(s))
