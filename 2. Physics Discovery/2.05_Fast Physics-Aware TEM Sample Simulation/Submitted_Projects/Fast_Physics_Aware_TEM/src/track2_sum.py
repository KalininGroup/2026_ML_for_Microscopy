import json, sys, numpy as np; from pathlib import Path
K = ("input", "input_clean", "meso660", "other_texture", "seed_texture", "target"); A = {k: [] for k in K}
print("%-24s" % "k at FRC 0.5 (score)", *["%-22s" % k for k in K])
for f in sorted(Path(sys.argv[1]).glob("*.json")):
    R = json.loads(f.read_text())
    for r in R: print("%-24s" % f.stem, *["%4.2f (%+.2f) c %+.3f   " % (r[k]["k"], r[k]["imp"], r[k]["corr"]) for k in K], "film %.2f  %.0f s / %.0f s" % (r["cls"][1], r["t"], r["t_target"]))
    for k in K: A[k].append(max(0, np.mean([r[k]["imp"] for r in R])))
print("%-24s" % ("SCORE (%d specimens)" % len(A["input"])), *["%-22.3f" % (sum(A[k]) / 17) for k in K])
