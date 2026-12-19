import numpy as np
from dev_ronch import *
from dev_loop import fit_multi, SC
m = tk.connect()
for seed in (101, 104):
    m.set(kV=200); m.challenge("corrector-ronch", seed=seed)
    ptrue = mis_to_p(m.reveal()["hidden"]["mis"])
    knob = -ptrue.copy()
    for D in (300, 600, 1200, 2400, -600, -1200):
        for d in (0.03 * abs(D), 0.08 * abs(D)):
            perts = [np.eye(10)[0] * d, np.eye(10)[0] * -d, np.eye(10)[1] * d, np.eye(10)[2] * d]
            p, _ = fit_multi(m, knob, perts, D=D)
            print(seed, f"D={D:6d} d={d:6.0f}", "err", np.round(p / SC, 2), "E", round(max_phase_error(p), 2))
    m.end_challenge()
