"""Track T, t13: are pieces of a drawn tip that are not connected with the apex real? Cut them or keep them?

    conda run -n microhack --no-capture-output python scratches/t13_pieces.py F:/track_t13/t13_last.pt

Own test sets only (not track B's tips, not its seeds). CPU, low priority. A piece: a connected region of the drawn map above -d that does
not hold the apex, d = 10 nm or the depth the surface reaches. Real: the true tip is above -d - 2 nm somewhere within 3 px of it.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t13_free_shape as t13                                         # noqa: E402
import t13_sim as sim                                                # noqa: E402

HY, HX = sim.HY, sim.HX


def cut(k, d):
    from scipy import ndimage
    parts, _ = ndimage.label(k >= -d)
    return np.where((k >= -d) & (parts != parts[HY, HX]), -200.0, k), parts


def err(a, b, d):
    a, b = np.maximum(a, -d), np.maximum(b, -d)
    m = (a > -d) | (b > -d)
    return float(np.abs(a - b)[m].mean())


if __name__ == "__main__":
    from scipy import ndimage
    from copilot.learned import free_shape as fs
    import torch
    t13.low_priority()
    torch.set_num_threads(4)
    net = fs.load(sys.argv[1])
    sets = {}
    with ProcessPoolExecutor(3, initializer=t13.low_priority) as ex:
        for name, jobs in {"lopsided, spikes": [(101, i, 12, "free", "spikes") for i in range(20)],
                           "organisers' damage, spikes (a fifth to a quarter double tips)": [(108, i, 12, "organisers", "spikes") for i in range(20)],
                           "round, spikes": [(105, i, 12, "round", "spikes") for i in range(10)],
                           "unchanged, spikes": [(106, i, 12, "nominal", "spikes") for i in range(10)]}.items():
            ds = list(ex.map(sim.windows, jobs))
            sets[name] = {q: np.concatenate([d[q] for d in ds]) for q in ("x", "map", "relief", "px")}
        rows = [r for rs in ex.map(t13.demo_job, [("new tips", s, "new") for s in range(700, 730)]) for r in rs]
        sets["demo scene, 30 new tips x 3 lines"] = dict(x=np.stack([r["x"] for r in rows]), map=np.stack([r["map"] for r in rows]),
                                                         relief=np.array([14.0] * len(rows)), px=np.ones(len(rows)))
    for name, s in sets.items():
        n = real = false = with_false = true_multi = kept = 0
        e0, e1, changed = [], [], []
        for x, t, r, p in zip(s["x"], s["map"], s["relief"], s["px"]):
            t = t.astype(np.float32)
            d = min(float(r), 10.0)
            k = fs.recentred(fs.draw(net, x[None], p)[0][0])
            c, parts = cut(k, d)
            near = ndimage.binary_dilation(t >= -d - 2, iterations=3)
            f = 0
            for j in range(1, parts.max() + 1):
                if j != parts[HY, HX]:
                    ok = (near & (parts == j)).any()
                    real += ok
                    f += not ok
            false += f
            with_false += f > 0
            multi = ndimage.label(t >= -d)[1] > 1
            true_multi += multi
            kept += multi and parts.max() > 1
            n += 1
            a, b = err(k, t, d), err(c, t, d)
            e0.append(a); e1.append(b)
            if parts.max() > 1:
                changed.append(b - a)
        ch = np.array(changed)
        print(f"{name} (n {n}): drawn pieces real {real}, not real {false} (in {with_false} maps); true tip has a separate piece in {true_multi}, "
              f"drawn with one in {kept}; error {np.mean(e0):.3f} nm as drawn, {np.mean(e1):.3f} cut; maps with pieces {len(ch)}: "
              f"cutting better in {int((ch < 0).sum())}, worse in {int((ch > 0).sum())}, mean change {ch.mean() if len(ch) else 0:+.2f} nm", flush=True)
