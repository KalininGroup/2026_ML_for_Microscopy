# %% [markdown]
# # 3.24: one SEM image with a given resolution
# The focus error and the astigmatism are found from a few quick images of the same field, with a physical model of the probe and no neural network. Official scorer; first option B (the in-process harness), then option A (the full twin).
# %%
import contextlib, io, warnings; warnings.filterwarnings("ignore")
import numpy as np, matplotlib.pyplot as plt
import evaluate
from mlm3.sem import open_session, grab
from mlm3.sem.score import score_s1
from solver import Solver
seen = []
def look(t):
    im = grab(t); seen.append((im, t.Get("AP_PIXEL_SIZE")[1] * 1e9)); return im
with contextlib.redirect_stdout(io.StringIO()): s = open_session("S1-a", seed=600, prefer="harness")
S = Solver(evaluate.Blind(s.twin), "S1-a", look); S.run(); r = score_s1(s)
print({k: r[k] for k in ("passed", "resolution_nm", "pixel_nm", "cnr", "time_s", "score")})
# %% [markdown]
# ## The images it took
# The first three images are 4 um of focus apart. The same gold particles are blurred by different amounts. Then pairs close to focus, and the delivered image.
# %%
n = len(seen); fig, ax = plt.subplots(2, (n + 1) // 2, figsize=(15, 5.2))
for a in ax.flat: a.axis("off")
for k, (a, (im, px)) in enumerate(zip(ax.flat, seen)): a.imshow(im, cmap="gray"); a.set_title("delivered, pixel %.2f nm" % px if k == n - 1 else "image %d, pixel %.0f nm" % (k + 1, px), fontsize=9)
plt.tight_layout(); plt.show()
# %% [markdown]
# ## How the estimate improves
# The truth is read only here, to check.
# %%
q = s.twin.TwinTruth(); best = -2 / 3 * s.twin.Get("AP_TWIN_CS")[1] * s.twin.Get("AP_TWIN_ALPHA")[1] ** 2 * 1e6      # best focus against the paraxial one
true = np.array([q["focus_offset_m"] * 1e6 - best, q["astig_um"][0] / 2, q["astig_um"][1] / 2])
print("true   focus %.2f, astigmatism %.2f %.2f um" % tuple(true))
for k, (t, C) in enumerate(S.trace): print("step %d focus %.2f, astigmatism %.2f %.2f um, largest error %.3f um" % (k + 1, *t, np.abs(t - true).max()))
# %% [markdown]
# ## Five more cases of each task
# %%
for task in ("S1-a", "S1-b", "S1-c"):
    R = [evaluate.case((task, k))[2] for k in range(601, 606)]
    print(task, "passed %d of 5, score %.3f, probe (nm)" % (sum(x["passed"] for x in R), np.mean([x["score"] for x in R])), np.round([x["resolution_nm"] for x in R], 2))
# %% [markdown]
# ## The same program on the full twin (option A)
# The twin starts with a 7 um aperture, and its stigmators and aperture are off-centre: the image moves when they or the focus change. Left out one after the other, the alignment steps show what they are for.
# %%
import os
from option_a import server, session
port = int(os.environ.get("PORT", 8424))
with server(port):
    for steps in ((), ("aperture", "neutral"), ("aperture", "neutral", "centre"), ("aperture", "neutral", "centre", "coma")):
        for task, k in (("S1-a", 3), ("S1-b", 3), ("S1-c", 3)):
            s = session(task, k, port)
            Solver(evaluate.Blind(s.twin), task, grab, steps=steps).run(); r = score_s1(s)
            print("%-38s %s passed %-5s probe %.2f nm, contrast-to-noise %.2f, %.1f s" % ("+".join(steps) or "no alignment", task, r["passed"], r["resolution_nm"], r["cnr"], r["time_s"]))
