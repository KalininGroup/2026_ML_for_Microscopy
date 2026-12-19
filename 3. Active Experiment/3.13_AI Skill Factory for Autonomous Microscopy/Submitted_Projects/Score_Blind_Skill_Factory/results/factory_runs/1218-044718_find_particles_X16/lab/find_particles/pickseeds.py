import numpy as np
for s in range(1, 120):
    rng = np.random.default_rng(s)
    rng.uniform(-2e-6, 2e-6); rng.uniform(-2e-6, 2e-6)
    lo = float(rng.choice([10, 20, 40]))
    asp = "compact" if rng.uniform() < 0.5 else "rod"
    if lo == 10:
        print(s, lo, asp)
