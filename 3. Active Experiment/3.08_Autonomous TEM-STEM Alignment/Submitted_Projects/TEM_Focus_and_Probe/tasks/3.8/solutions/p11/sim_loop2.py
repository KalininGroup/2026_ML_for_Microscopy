import sys, time, numpy as np, torch
sys.path.insert(0, "p11"); import sim_loop as sl, lmag, refine
torch.set_num_threads(4)
def run(p_true, iters=3, delta=2.0):
    knob = np.zeros(10); used = 0; t0 = time.time()
    for it in range(iters):
        I0 = sl.img(p_true + knob); used += 1
        meas, imgs, knobs = [], [I0], [knob.copy()]
        for k in (0, 1, 2):
            dp = np.zeros(10); dp[k] = delta
            I1 = sl.img(p_true + knob + dp); used += 1
            meas.append((lmag.shifts_fast(I0, I1), dp)); imgs.append(I1); knobs.append(knob + dp)
        est, A, b, w = lmag.solve(meas)
        knob = knob - est
        s, E = sl.score(p_true + knob)
        print(f" lmag it{it} used {used} score {s} E {E:.2f} n={len(b)//2} t={time.time()-t0:.0f}s resid", np.round(p_true + knob, 2), flush=True)
    # exact refinement on the last set of images (mis estimate = -knob_before... use images with their knobs)
    mis0 = -knob  # current estimate of mis
    for blur_it in range(3):
        mis, loss = refine.refine(mis0, imgs, knobs, iters=25)
        s, E = sl.score(p_true - mis)
        print(f" refine{blur_it} loss {loss:.4f} score {s} E {E:.2f} t={time.time()-t0:.0f}s resid", np.round(p_true - mis, 2), flush=True)
        mis0 = mis
    return s
rng = np.random.default_rng(int(sys.argv[1]))
for ep in range(int(sys.argv[2])):
    p = sl.draw(rng); print("episode", ep, np.round(p, 1), flush=True); run(p)
