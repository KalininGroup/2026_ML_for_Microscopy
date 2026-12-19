"""Run one challenge on the twin and score it.

  python scripts/run_challenge.py c1 --fmax 2e-9 [--sample '{"profile":"lamellar","depth":2e-8}']
         [--probe AC240] [--scan '{"points":128,"lines":32}'] [--keep]

--sample / --probe set up a test condition first (reset to defaults, then these). Without
them the account's present settings are used as they are (as the evaluator would).
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afmac.client import SmartAFM
from afmac import core, challenges as ch

RES = Path(__file__).resolve().parents[1] / "results"


def setup(twin, sample=None, probe=None, scan=None):
    if sample is not None or probe is not None:
        twin._call("POST", "/api/settings/reset", {"part": "params"})
        twin.put_settings(params={"probe": probe or "AC240"})
        if sample:
            twin.put_settings(params=sample)
    if scan:
        twin.put_settings(scan=scan)


def run(twin, which, fmax=None, log=print):
    if which == "c1":
        return ch.best_image_under_force(twin, fmax, log=log)
    if which == "c2":
        return ch.lowest_force_repulsive(twin, log=log)
    if which == "c3":
        return ch.fastest_attractive(twin, log=log)
    if which == "c4":
        return ch.self_tuning_feedback(twin, log=log)
    if which == "default":
        return ch.twin_defaults_image(twin, log=log)
    raise SystemExit(f"unknown challenge {which}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which")
    ap.add_argument("--fmax", type=float, default=2e-9)
    ap.add_argument("--sample", default=None)
    ap.add_argument("--probe", default=None)
    ap.add_argument("--scan", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    twin = SmartAFM()
    setup(twin, json.loads(a.sample) if a.sample else None, a.probe, json.loads(a.scan) if a.scan else None)
    t0 = time.time()
    res = run(twin, a.which, a.fmax)
    sc = core.image_score(res, force_limit=a.fmax if a.which == "c1" else None)
    res["score"] = sc
    name = f"{a.which}{('_' + a.tag) if a.tag else ''}_{time.strftime('%H%M%S')}.json"
    RES.mkdir(exist_ok=True)
    core.save(res, RES / name)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in sc.items()}, indent=0))
    if "choice" in res:
        print("choice", {k: v for k, v in res["choice"].items() if k != "candidates"})
    print(f"total {time.time()-t0:.0f} s -> {name}")
