"""mk3: try2/skill.py = try0/skill.py (best version, code unchanged) + a docstring note on what was tested and not adopted."""
BASE = "<repo>/results/factory_runs/1218-061128_find_particles_X22/"
s = open(BASE + "loop1/find_particles/try0/skill.py").read()
anchor = "- Known loss (not fixed here):"
assert anchor in s
note = """- Tested on saved tiles with ground truth and NOT adopted (so the code is unchanged from the previous version):
  * Taking the median of w, l, area and fill over all complete copies of a body seen in overlapping tiles (instead of the
    copy farthest from its tile edge). The copies are independent samplings, so the width scatter should fall, but F1
    changed by +0.022 / -0.033 / +0.044 / 0.000 on four 40-120 nm rod seeds and -0.016 / -0.018 on a 20-60 nm compact
    and a 10-30 nm rod seed: no gain beyond the ~0.03 scatter of one seed. The dominant error of a rod is its LENGTH
    (measured l / true length: median 0.89, 10th percentile 0.43, i.e. some rods stand out of the image plane or have
    weak ends), which is the same in every copy, while the width (measured / true: median 0.98, 10-90 % range
    0.87-1.13) is already good. Copies cannot cure a systematic projection loss.
  * Cube formula D = 1.2407 x side for filled rectangles with a lower fill threshold (0.8 / 0.7 / 0.6 instead of 0.9) on a
    saved 20-60 nm compact specimen: F1 0.636 -> 0.641 / 0.650 / 0.657. The sign is as expected (+9 % in D) but the gain
    is small and a filled disc has fill 0.785, so a threshold below 0.8 would call spheres cubes; not adopted. On that
    specimen most true cubes (about 800 of 1000 matched) are measured at ~0.30 x their true D (only the dark fringe is
    seen), so the missing recall of compact 20-60 nm queries is weak contrast, not the formula.
"""
s = s.replace(anchor, note + anchor, 1)
open(BASE + "loop1/find_particles/try2/skill.py", "w").write(s)
print("written", len(s.splitlines()))
