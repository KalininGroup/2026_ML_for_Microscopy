import sys, numpy as np
from dev_sym import *
D2 = float(sys.argv[1]) if len(sys.argv) > 1 else 600
seeds = range(int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else range(101, 121)
m = tk.connect(); scores = []
for seed in seeds:
    m.set(kV=200); m.challenge("corrector-ronch", seed=seed)
    ptrue = mis_to_p(m.reveal()["hidden"]["mis"]); knob = np.zeros(10); used = 0; Es = []
    plan = [(0,)] * 2 + [(D2, -D2)] * 5
    for Ds in plan:
        p, n = measure(m, knob, Ds); used += n
        knob = knob - p
        Es.append(round(max_phase_error(knob + ptrue), 2))
    acquire(m, knob); sc = m.score(); scores.append(sc["score"])
    print(seed, "used", used + 1, "E", Es, "score", sc["score"], flush=True)
    m.end_challenge()
print("mean", np.mean(scores), "min", np.min(scores))
