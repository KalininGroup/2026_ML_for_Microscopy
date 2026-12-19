"""before_after.png: the same field as found and as delivered, on both simulators (S1-a, one case).   python figure.py CASE"""
import contextlib, io, os, sys
import evaluate                                       # sets the paths
from mlm3.sem import open_session, grab
from mlm3.sem.score import score_s1
from option_a import server, session
from solver import Solver
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
seed, port = int(sys.argv[1]), int(os.environ.get("PORT", 8424))


def harness(task, seed, port):
    with contextlib.redirect_stdout(io.StringIO()): return open_session(task, seed=seed, prefer="harness")


fig, axes = plt.subplots(2, 2, figsize=(11, 8.8))
with server(port):
    for ax, name, start in zip(axes, ("Option A, full twin", "Option B, fast simulator"), (session, harness)):
        s = start("S1-a", seed, port); t = s.twin
        if int(t.Get("DP_APERTURE")[1]) != 0: t.Set("DP_APERTURE", 0)
        t.Set("AP_TWIN_CONDENSER", 6.8); t.Set("DP_IMAGE_STORE", "1024 * 768"); t.Set("AP_MAG", 1003.4e-3 / (1024 * .95e-9)); t.Execute("CMD_SCANRATE2")
        first, ra = grab(t), score_s1(s)
        s = start("S1-a", seed, port)
        last = Solver(evaluate.Blind(s.twin), "S1-a", grab).run(); rb = score_s1(s)
        print(name, ra, rb)
        for x, im, title in zip(ax, (first, last), ("%s. As found: beam %.0f nm" % (name, ra["resolution_nm"]), "Delivered after %.1f s: beam %.1f nm, contrast-to-noise %.1f" % (rb["time_s"], rb["resolution_nm"], rb["cnr"]))):
            x.imshow(im, cmap="gray", vmin=0, vmax=255); x.set_title(title, fontsize=11); x.axis("off")
            x.plot([40, 40 + 200 / .95], [735, 735], color="white", lw=4); x.text(40, 715, "200 nm", color="white", fontsize=11, weight="bold")
fig.tight_layout(); fig.savefig("before_after.png", dpi=110)
