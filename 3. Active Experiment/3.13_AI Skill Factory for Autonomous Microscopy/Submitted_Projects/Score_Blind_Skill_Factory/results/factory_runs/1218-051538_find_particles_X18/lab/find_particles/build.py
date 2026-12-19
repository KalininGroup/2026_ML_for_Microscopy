"""Build try1/skill.py from try0 (header: detector, helpers) + the new tail (robust placement, gap filling)."""
LAB = "<repo>/results/factory_runs/1218-051538_find_particles_X18/lab/find_particles/"
RUN = "<repo>/results/factory_runs/1218-051538_find_particles_X18/loop1/find_particles/"
src = open(RUN + "try0/skill.py").read().split("\n")
i_run = next(i for i, l in enumerate(src) if l.startswith("def run("))
head = "\n".join(src[:i_run]).rstrip("\n") + "\n\n\n"
tail = open(LAB + "tail.txt").read().replace('        if tiles[k]["ij"] is None and False:\n            continue\n', "")

doc_add = '''- Robust tile placement (new): a pair shift is accepted only with a clear phase-correlation peak and a normalised
  correlation on the overlap >= 0.15; the least-squares fit of all accepted pairs is then repeated, each time dropping
  the equation with the largest residual (> 5 px) while the tile graph stays connected. Reason: a single spurious
  low-overlap diagonal pair (NCC 0.10, residual 630 px) pulled the other eight tiles by 10-30 px (30-90 nm, more than the
  match tolerance of a 10-30 nm particle) and tilted the measured camera rotation by 0.14 deg in one run of the twin
  (F1 0.18 instead of 0.64). The median residual of the accepted pairs and the number of dropped pairs are returned.
- Gap filling (new): the stage travels only about 53-118 % of the commanded step, so the 3 x 3 raster can leave strips of
  the +-3 um box unimaged (coverage 0.83-0.98 observed), and every missing strip is missing recall. After the first
  registration, while less than 97 % of the box is covered (and at most 3 times), one more tile is taken at the centre
  that covers most of the still uncovered area. Its stage command is that of the nearest registered tile plus the wanted
  shift divided by the measured median travel ratio; the command is only a rough aim, the tile is placed by registration.
'''
marker = '"""\nimport math'
assert marker in head
head = head.replace(marker, doc_add + marker, 1)
head = head.replace("(measured 65-105 %, different", "(measured 53-118 %, different")
const_after = "OUTLINE_MIN_AREA_FRAC = 0.4"
i = head.index(const_after)
j = head.index("\n", i)
consts = '''
PAIR_NCC_MIN = 0.15                                   # smallest normalised overlap correlation of an accepted tile pair
PAIR_PEAK_MIN = 8.0                                   # smallest phase-correlation peak (in sigma) of an accepted tile pair
RESID_MAX_PX = 5.0                                    # a pair equation whose fit residual exceeds this is dropped
COVER_TARGET = 0.97                                   # take extra tiles until this fraction of the box is imaged
MAX_EXTRA_TILES = 3
MIN_GAIN_FRAC = 0.015                                 # an extra tile must cover at least this fraction of the box anew'''
head = head[:j] + consts + head[j:]
open(RUN + "try1/skill.py", "w").write(head + tail)
print("written", len(head + tail))
