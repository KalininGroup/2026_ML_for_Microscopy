"""How many settings look like the sharpest one? Counts the local maxima of the band sharpness (no better image one step away on any axis)
in each recorded field, and prints those nearest to the expert's setting. python maxima.py, after tables.sh."""
import numpy as np
from focus import reduce

AX = [(a, s) for a in range(3) for s in (1, -1)]
for k in range(1, 41):
    z = np.load(f"../../outputs/3.25/tables/vol_{k:02d}.npz"); F = reduce(z["P"])[2][2:-2, 2:-2, 2:-2]; h = F.shape[0] // 2
    G = np.pad(F, 1, constant_values=-99); top = np.all([F > np.roll(G, s, a)[1:-1, 1:-1, 1:-1] for a, s in AX], 0)
    q = np.argwhere(top) - h; q = q[np.argsort(np.abs(q).sum(1))]
    print(f"field {k:02d}: {len(q)} maxima; nearest (focus, stig x, stig y: power relative to the optimum)",
          ", ".join(f"({a:+d},{b:+d},{c:+d}): {np.exp(F[a + h, b + h, c + h] - F[h, h, h]):.2f}" for a, b, c in q[1:5]))
