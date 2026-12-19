"""M3 - calibra por tipo de hueco, evalua en casos retenidos y (opcional) puntua en el servidor.

Uso:  python run_m3.py afm_height [stem ...] [--check] [--n 18]
"""
import json
import os
import sys
import time

import numpy as np

from data import DATA_DIR, DATASETS, MASK_KINDS, OUT_DIR, ch, kind_fractions, load
from evaluate import average, pretty
from uncertainty import evaluate, fit, make_cases, predict


def run(ds, n_cases=18, check=False, seed=0):
    data, manifest = load(ds)
    fr = kind_fractions(manifest)
    allfr = [f for v in fr.values() for f in v]
    imgs = {sid: d["masked"] for sid, d in data.items()}
    rng = np.random.default_rng(seed)
    params = {}
    report = {}
    t0 = time.time()
    for kind in MASK_KINDS:
        cases = make_cases(imgs, fr.get(kind) or allfr, kind, n_cases, rng)
        cut = max(2, int(len(cases) * 2 / 3))
        train, test = cases[:cut], cases[cut:]
        p_tr = fit(train)
        raw = average(evaluate(test, p_tr, k_override=1.0))
        cal = average(evaluate(test, p_tr))
        params[kind] = fit(cases)  # parametros finales con todos los casos
        report[kind] = {"raw": raw, "calibrated": cal, "k_train": p_tr["k"], "weights": params[kind]["weights"]}
        print(f"\n[{ds}/{kind}] k={p_tr['k']:.2f} pesos={ {k: round(v, 2) for k, v in params[kind]['weights'].items()} }")
        print("  sin calibrar:", pretty(raw))
        print("  calibrado   :", pretty(cal))
    print(f"\n{ds}: calibracion lista en {time.time() - t0:.0f}s")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"params_{ds}.json"), "w") as f:
        json.dump(params, f, indent=2)
    with open(os.path.join(OUT_DIR, f"heldout_{ds}.json"), "w") as f:
        json.dump(report, f, indent=2)

    if check:
        preds = {}
        for sid, d in data.items():
            masked = np.array(d["masked"], dtype=np.float64)
            mean, std = predict(masked, params[manifest[sid]["mask_kind"]])
            preds[sid] = {"mean": mean, "std": std}
        res = ch.check(preds, ds, data_dir=DATA_DIR, verbose=True, show_maps=False)
        res.pop("maps", None)
        with open(os.path.join(OUT_DIR, f"check_{ds}.json"), "w") as f:
            json.dump(res, f, indent=2)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    check = "--check" in args
    n = 18
    if "--n" in args:
        n = int(args[args.index("--n") + 1])
    names = [a for a in args if a in DATASETS] or DATASETS
    for ds in names:
        run(ds, n_cases=n, check=check)


if __name__ == "__main__":
    main()
