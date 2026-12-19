"""Diffraction fit robustness: several truths x several noise realisations (fixed seeds)."""
import sys; sys.path.insert(0, "c1_twin")
import synth, diff_fit, numpy as np
base = synth.base_profile(); out = []
for seed in (11, 4, 13, 1):
    truth = synth.random_profile(seed); clean = synth.render(truth, parts=("diff",))["diff"]
    for ns in (0, 1, 2):
        pat = synth.noisy(clean, np.random.default_rng(seed * 7 + ns))
        est, f = diff_fit.fit_diff(pat, base)
        e = (est["camLCal"] - truth["camLCal"], est["ellip"] - truth["ellip"], ((est["ellipAng"] - truth["ellipAng"] + 90) % 180) - 90)
        sc = [100 * np.exp(-abs(e[0]) / .005), 100 * np.exp(-abs(e[1]) / .003)]
        out.append(sc)
        print(seed, ns, "camL err %.4f ellip err %.4f ang err %.1f cost %.2f  scores camL %.0f ellip %.0f" % (e + (f,) + tuple(sc)), flush=True)
print("mean camL score %.1f ellip score %.1f" % tuple(np.mean(out, 0)))
