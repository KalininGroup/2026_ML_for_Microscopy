"""Time the corrector when every quality check fails (forces all retries), on one practice seed."""
import sys, time
sys.path.insert(0, "../../ext/TEM-view-hackathon-2026/kit")
import temview_kit as tk, submission as sub
sub.GOOD = 0.0; m = tk.connect(); m.set(kV=200); m.challenge("corrector-ronch", seed=32); t = time.time(); log = []
sub.corrector(m, log); print("worst case %.0f s" % (time.time() - t), "score", m.score()["score"], log)
