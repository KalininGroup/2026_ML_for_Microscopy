"""Inject sign flips and uniform offsets, hidden from the metadata, and count how many PFM Guard finds."""

# injected faults, hidden from the metadata: image-only detection
import numpy as np
from pfm_guard import check

rng = np.random.default_rng(0)
for t in ("CC", "DD", "HH"):
    X = np.load("DD_fixed.npz")["X"] if t == "DD" else np.load(t + "_raw.npz")["X"]
    if t == "HH":
        X = X.reshape(len(X), 256, 2, 256, 2).mean((2, 4))
    typ = np.median(abs(X))
    b, _ = check(X)
    fa = b.inversion.sum()
    hit = ex = 0
    n = 40
    for _ in range(n):
        k = rng.integers(2, len(X) - 2)
        Y = X.copy()
        Y[k:] *= -1
        r, _ = check(Y)
        f = r.frame[r.inversion].tolist()
        hit += k in f
        ex += len([q for q in f if q != k])
    print(
        t,
        "false inversions on clean series",
        fa,
        "| injected sign flips found %d/%d, extra alarms %d" % (hit, n, ex),
        end=" | ",
    )
    out = []
    ok = [k for k in range(2, len(X) - 2) if not b.background[k - 1]]
    for s in (0.1, 0.2, 0.4, 0.8):
        h = 0
        for _ in range(n):
            k = rng.choice(ok)
            Y = X.copy()
            Y[k:] += s * typ * rng.choice([-1, 1])
            r, _ = check(Y)
            h += bool(r.background[k - 1])
        out.append((s, h))
    print("uniform offset (x typical signal): found of 40", out)
