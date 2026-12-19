# per-aberration error from an experiment output: |fit - true| / |true| for each vector term
import sys, re
import numpy as np

pairs = [("C1",), ("A1x", "A1y"), ("B2x", "B2y"), ("A2x", "A2y"), ("C3",), ("A3x", "A3y")]
for line in open(sys.argv[1]):
    if "sign -1" in line:
        continue
    head = line.split("  ")[0]
    v = dict((m[0], (float(m[1]), float(m[2]))) for m in re.findall(r"(\w+) (-?\d+)/(-?\d+)", line.split("  ", 1)[1]))
    out = []
    for p in pairs:
        t = np.sqrt(sum(v[k][0]**2 for k in p)); e = np.sqrt(sum((v[k][1] - v[k][0])**2 for k in p))
        out.append(f"{p[0][:2]} {e / t * 100:4.0f}%")
    print(head.replace(" sign +1", ""), " | ", "  ".join(out))
