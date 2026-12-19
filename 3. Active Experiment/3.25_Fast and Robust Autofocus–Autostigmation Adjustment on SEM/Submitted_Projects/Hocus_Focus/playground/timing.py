"""Compute time per method on one core: reading scores out of each image, plus deciding what to do next.

    python timing.py [--data FOLDER] [--per 5]      -> reports/data/timing.json

--per episodes per sample (default 5, so 200). Each runs twice: the second time all image scores are cached, so it times the decisions alone.
Loading images from disk and drawing the benchmark's simulated images are left out, because a microscope does neither.
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import argparse
import json
import platform
import random
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def cpu():
    try:
        return next(line.split(":")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def main():
    from serve import find_data
    from benchmark import OUT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data")
    ap.add_argument("--per", type=int, default=5)
    ap.add_argument("methods", nargs="*", help="only these; the others in timing.json are kept")
    a = ap.parse_args()
    os.environ["SEM_DATA"] = str(find_data(a.data))
    import cv2
    cv2.setNumThreads(1)
    import methods as M
    import feat                                # v4's image features, on sys.path through its env.py
    now, cpu_now = time.perf_counter, time.process_time
    agent, policy = M.rl_agent.load()
    rng = random.Random(0)
    starts = [(v, k) for v in sorted(M.info()) for k in rng.sample(sorted(M.volume(v).files), a.per)]
    folds = {v: i for i, f in enumerate(M.MAPS.folds()) for v in f["val"]}
    starts.sort(key=lambda s: folds[s[0]])     # the maps search keeps 4 sets of maps in memory

    load, images = [], []
    for v, k in starts:
        t = now()
        images.append(cv2.imread(str(M.volume(v).files[k]), cv2.IMREAD_GRAYSCALE))
        load.append(now() - t)
    lmin = lambda im: agent.steer_lmin_s2(im, 2.0)
    score = {"beacon": M.beacon.normvar, "bofocus": lmin, "bayes_fair": lmin, "bayes80_fair": lmin, "v4": feat.extract, "rl": policy.features, "dfd2": M.dfd2_features,
             "dfd2_notie": M.dfd2_features, "kms": feat.extract, "dfd": lambda im: M.volume("vol_01").bins.spectrum(im.astype(float))}
    old = json.loads((OUT / "timing.json").read_text()) if a.methods and (OUT / "timing.json").exists() else {"methods": {}}
    score = {m: f for m, f in score.items() if not a.methods or m in a.methods}
    out = {"cpu": cpu(), "threads": 1, "episodes": len(starts), "load_png_ms": 1e3 * float(np.median(load)), "methods": {}}

    sim, spent = M.rl_agent.simulator(M.DATA), [0.0]
    for name in ("step", "reset"):             # the stand-in for the microscope: not the agent's time
        def timed(*a, _f=getattr(sim, name), **k):
            t = now()
            try:
                return _f(*a, **k)
            finally:
                spent[0] += now() - t
        setattr(sim, name, timed)

    for m, f in score.items():
        per, cper = [], []
        for im in images * 2:
            t, c = now(), cpu_now()
            f(im)
            per.append(now() - t)
            cper.append(cpu_now() - c)
        each, ceach = float(np.median(per[len(images):])), float(np.median(cper[len(images):]))
        first = now()
        M.RUN[m](*starts[0])
        first = now() - first
        total, decide, count, ctotal = [], [], [], []
        for v, k in starts:
            M.RUN[m](v, k)
            spent[0], t, c = 0.0, now(), cpu_now()
            steps, *_ = M.RUN[m](v, k)
            d, cd = now() - t - spent[0], cpu_now() - c - spent[0]
            n = sum(s["kind"] != "return" for s in steps)
            decide.append(d)
            count.append(n)
            total.append(d + n * each)
            ctotal.append(cd + n * ceach)
        ms = lambda x: {"median": round(1e3 * float(np.median(x)), 1), "p90": round(1e3 * float(np.percentile(x, 90)), 1)}
        out["methods"][m] = {"image_ms": round(1e3 * each, 2), "episode_ms": ms(total), "decide_ms": ms(decide),
                             "per_image_ms": ms([t / n for t, n in zip(total, count)]), "cpu_episode_ms": ms(ctotal), "first_run_s": round(first, 2)}
        if m == "kms":                         # the trained search runs its first requests on the GPU when there is one
            import torch
            out["methods"][m]["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        print(m, out["methods"][m], flush=True)
    out["methods"] = {**old["methods"], **out["methods"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timing.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
