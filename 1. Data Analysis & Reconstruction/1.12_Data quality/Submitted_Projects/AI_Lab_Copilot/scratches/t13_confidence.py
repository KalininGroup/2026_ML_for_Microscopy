"""Track T, t13: is the network's own error estimate (log_err head, trained alongside) a usable confidence? And is it high on flat scenes?

    conda run -n microhack --no-capture-output python scratches/t13_confidence.py <checkpoint>

Own streams 120-125 (never used elsewhere: test windows, tips drawn fresh, never trained). --cpu: no GPU, two workers. Per window: true map error (bounded, best shift, as the evaluation) and the network's estimate.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t13_sim as sim                                                # noqa: E402

if __name__ == "__main__":
    import torch
    import t13_free_shape as t13
    from copilot.learned import free_shape as fs
    torch.backends.mha.set_fastpath_enabled(False)
    dev = "cpu" if "--cpu" in sys.argv else "cuda"
    torch.set_num_threads(4)
    t13.low_priority()
    t13.torch, t13.F, t13.DEV = torch, torch.nn.functional, dev
    net = fs.load(sys.argv[1], dev)
    sets = {"unchanged, organisers' surfaces": (120, "nominal", "organisers"), "unchanged, sparse surfaces": (121, "nominal", "sparse"),
            "unchanged, spikes": (122, "nominal", "spikes"), "lopsided, organisers' surfaces": (123, "free", "organisers"),
            "lopsided, sparse surfaces": (124, "free", "sparse"), "lopsided, spikes": (125, "free", "spikes")}
    rows = []
    with ProcessPoolExecutor(2 if dev == "cpu" else 4, initializer=t13.low_priority) as ex:
        for name, (st, fam, sc) in sets.items():
            ds = list(ex.map(sim.windows, [(st, i, 12, fam, sc) for i in range(10)]))
            d = {q: np.concatenate([x[q] for x in ds if len(x["x"])]) for q in ds[0]}
            K, E = [], []
            for p in np.unique(d["px"]):
                i = np.flatnonzero(d["px"] == p)
                for a in range(0, len(i), 16):
                    k, e = fs.draw(net, d["x"][i[a:a + 16]], p)
                    K.append((i[a:a + 16], k, e))
            order = np.concatenate([q[0] for q in K])
            k = np.concatenate([q[1] for q in K])[np.argsort(order)]
            e = np.concatenate([q[2] for q in K])[np.argsort(order)]
            T = torch.from_numpy(d["map"].astype(np.float32)).to(dev)
            err = t13.aligned_error(torch.from_numpy(k).to(dev), T, torch.from_numpy(d["relief"].astype(np.float32)).to(dev),
                                    torch.from_numpy(d["px"].astype(np.float32)).to(dev), 0.0, True).cpu().numpy()
            est = np.exp(e) - 0.05
            rows.append((name, err, est, d["relief"]))
            print(f"{name}: n {len(err)}, true error {err.mean():.2f} nm (median {np.median(err):.2f}), own estimate {est.mean():.2f} nm, "
                  f"relief median {np.median(d['relief']):.1f} nm", flush=True)
    from scipy.stats import spearmanr
    for name, e1, s1, _ in rows:
        print(f"within {name}: rank correlation {spearmanr(s1, e1)[0]:.2f}", flush=True)
    for word in ("spikes", "organisers'", "sparse"):
        sel = [r for r in rows if word in r[0]]
        e1, s1 = np.concatenate([r[1] for r in sel]), np.concatenate([r[2] for r in sel])
        print(f"within {word} (unchanged and lopsided tips together, n {len(e1)}): rank correlation {spearmanr(s1, e1)[0]:.2f}", flush=True)
    err = np.concatenate([r[1] for r in rows]); est = np.concatenate([r[2] for r in rows])
    print(f"all: rank correlation estimate vs true error {spearmanr(est, err)[0]:.2f}; worst quarter by estimate: true error "
          f"{err[est >= np.quantile(est, .75)].mean():.2f} nm, best quarter {err[est <= np.quantile(est, .25)].mean():.2f} nm")
