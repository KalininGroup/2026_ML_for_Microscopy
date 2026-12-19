"""python evaluate.py FIRST LAST [task ...]: official scorer on the kit's harness (option B), one process per case.
METHOD=fixed or sharp runs a simple rival of simple.py instead; DRIFT=1 switches on drift."""
import contextlib, io, os, sys, time
from multiprocessing import Pool
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, ROOT + "/ext/MLM3_Challenges")


class Blind:
    """What the program under test gets: the microscope without the calls that know the truth (all names starting with Twin) and without
    the read-backs of the beam, except the beam angle of the instrument model (allowed by the rules, see solver.py)."""
    def __init__(self, twin): self._twin = twin
    def Get(self, name, *a):
        if (name.startswith("AP_TWIN") and name != "AP_TWIN_ALPHA") or name in ("AP_IPROBE", "AP_PROBE_SIZE"): raise PermissionError("not used by this program: " + name)
        return self._twin.Get(name, *a)
    def __getattr__(self, name):
        if name.startswith("Twin"): raise PermissionError("hidden truth: " + name)
        return getattr(self._twin, name)


def case(a):
    task, seed = a
    from mlm3.sem import open_session, grab
    from mlm3.sem.score import score_s1
    from simple import METHODS
    with contextlib.redirect_stdout(io.StringIO()):
        s = open_session(task, seed=seed, prefer="harness", stage_errors=bool(os.environ.get("DRIFT")))
    path = "/tmp/s324_%d.tif" % os.getpid()
    S = METHODS[os.environ.get("METHOD", "ours")](Blind(s.twin), task, lambda t: grab(t, path))
    cpu = time.time(); S.run(); cpu = time.time() - cpu
    r = score_s1(s)
    r["rate"] = s.twin.Get("DP_SCANRATE")[1]; q = s.twin.TwinTruth()                                            # only to report the error of the estimate
    best = -2 / 3 * s.twin.Get("AP_TWIN_CS")[1] * s.twin.Get("AP_TWIN_ALPHA")[1] ** 2 * 1e6                        # best focus against the paraxial one, only for this report
    true = np.array([q["focus_offset_m"] * 1e6 - best, q["astig_um"][0] / 2, q["astig_um"][1] / 2])
    e = [(t - true, np.sqrt(np.diag(C))) for t, C in S.trace]
    return task, seed, r, e, 3 + 2 * (len(S.trace) - 1), cpu, true


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    tasks = sys.argv[3:] or ["S1-a", "S1-b", "S1-c"]
    with Pool(int(os.environ.get("N", 12))) as p:
        R = []
        for r in p.imap_unordered(case, [(t, s) for t in tasks for s in range(a, b + 1)]):
            R.append(r); t, s, q, e, n, c, true = r
            print("%s %d %s score %.4f d50 %.2f px %.2f cnr %.2f time %.2f s, %d test images, %.0f s cpu | true" % (t, s, "pass" if q["passed"] else "FAIL", q["score"], q["resolution_nm"],
                  q["pixel_nm"], q["cnr"], q["time_s"], n, c), np.round(true, 2), "err", " / ".join("%s sd %s" % (np.round(x, 3), np.round(d, 3)) for x, d in e), "scan rate", q["rate"], flush=True)
    for t in tasks:
        q = [r[2] for r in R if r[0] == t]
        print("MEAN %s passed %d of %d score %.4f time %.2f s" % (t, sum(x["passed"] for x in q), len(q), np.mean([x["score"] for x in q]), np.mean([x["time_s"] for x in q])))
