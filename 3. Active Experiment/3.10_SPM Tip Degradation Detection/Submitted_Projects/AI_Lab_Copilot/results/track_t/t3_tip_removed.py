"""Track T: is the image closer to the true surface after removing the estimated tip (erosion)? Plus double-tip strata.

    conda run -n microhack --no-capture-output python results/track_t/t3_tip_removed.py <checkpoint.pt> [scans per list]

Per damaged scan of tune / tune_sparse one window ending at least 60 lines after the onset. The network's map for that
window erodes the scan rows L-55 .. L+40 (rows after L are used too: a finished image, not the live edge; all rows lie
after the change). Error: RMS (nm) of image - true surface over the newest 16 rows x 512 columns, after removing the
median difference. Compared: raw image, eroded with the nominal tip, the network's map, and the TRUE tip (ceiling:
what erosion can give with this noise). Only windows where the changed tip alters the noise-free image by > 0.3 nm.
"table": medians over scans with 95 % ranges, incl. the tip-shape error (rms height difference down to the scene's relief,
apexes aligned). Double tips also: map error (bounded, as in t2_fair_eval) split by whether the second apex can reach the surface.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from copilot.learned import data          # noqa: E402
from copilot.official import datasets     # noqa: E402

HALF = data.KERNEL_HALF
NAMES = ("blunting", "fracture", "double tip", "debris")


def cut(job):
    from copilot.contracts import TipParams, render_tip
    name, i = job
    lab = datasets.label(name, i)
    lo = lab["onset_line"] + 60
    if not lab["degradation_class"] or max(lo, 127) > datasets.N - 42:
        return None
    rng = np.random.default_rng([lab["seed"], 11])
    line, c0 = int(rng.integers(max(lo, 127), datasets.N - 41)), int(rng.integers(72, datasets.N - 512 - 72))
    scan = datasets.generate(lab)
    _, tips, twin = datasets._sim()
    px = lab["pixel_size_nm"]
    sched = tips.tip_schedule(tips.CLASSES[lab["degradation_class"]], lab["onset_line"], **lab["tip_params"])
    clean = twin.dilate_rows(scan["true_surface"], tips.tip_schedule("clean", -1), px)
    rows, cols = slice(line - 55, line + 41), slice(c0 - 72, c0 + 584)
    inner = (slice(line - 15, line + 1), slice(c0, c0 + 512))
    d = scan["ideal"][inner].astype(float) - clean[inner]
    tip = TipParams.from_auburn(sched[line])
    lobe = tip.lobes[0] if tip.lobes else None
    surf = scan["true_surface"]
    return {"x": data.prepare(scan["height_trace"], scan["height_retrace"], line, c0), "px": px,
            "img": scan["height_trace"][rows, cols].astype(float), "surf": surf[rows, cols].astype(float),
            "true": render_tip(tip, px, HALF), "nominal": render_tip(TipParams(), px, HALF),
            "cls": lab["degradation_class"], "list": name, "kind": lab["sample_category"],
            "vis": float(np.abs(d - np.median(d)).max()), "relief": float(np.ptp(surf[rows, cols])),
            "recess": lobe.recess_nm if lobe else 0.0, "entry": i}


def score(r):
    from copilot.tip.villarrubia import erode
    truth = r["surf"][40:56, 72:584]

    def err(img):
        d = img[40:56, 72:584] - truth
        return float(np.sqrt(np.mean((d - np.median(d)) ** 2)))

    def off(k):
        a, b = np.maximum(k, -r["relief"]), np.maximum(r["true"], -r["relief"])
        n = max(((a > -r["relief"]) | (b > -r["relief"])).sum(), 1)
        return float(np.abs(a - b).sum() / n)
    out = {k: r[k] for k in ("cls", "list", "kind", "vis", "relief", "recess", "entry", "px")}
    out["raw"] = err(r["img"])
    for k in ("nominal", "network", "true"):
        out[k] = err(erode(r["img"], r[k], step=0.01))

    def rms(k):                                       # tip-shape error: rms height difference, apexes aligned
        a, b = np.maximum(k, -r["relief"]), np.maximum(r["true"], -r["relief"])
        m = (a > -r["relief"]) | (b > -r["relief"])
        return float(np.sqrt(np.mean((a - b)[m] ** 2))) if m.any() else 0.0
    out |= {"tip_rms": rms(r["network"]), "tip_rms_nominal": rms(r["nominal"])}
    return out | {"map_error": off(r["network"]), "map_error_nominal": off(r["nominal"])}


def main(checkpoint, n):
    import torch
    from copilot.learned.infer import TipEstimator
    from copilot.learned.tipnet import build_model
    t0 = time.perf_counter()
    ck = torch.load(checkpoint, map_location="cuda", weights_only=False)
    net = build_model(ck["config"]["model"]).cuda().eval()
    net.load_state_dict(ck["model"])
    rows = []
    with ProcessPoolExecutor(8) as pool, torch.inference_mode():
        for name in ("tune", "tune_sparse"):
            for a in range(0, n, 80):
                part = [r for r in pool.map(cut, [(name, i) for i in range(a, min(a + 80, n))]) if r]
                if not part:
                    continue
                x = torch.from_numpy(np.stack([r.pop("x") for r in part]).astype(np.float32)).cuda()
                ks = net(x, torch.tensor([r["px"] for r in part], dtype=torch.float32).cuda())["kernel"].cpu().numpy()
                for r, k in zip(part, ks):
                    r["network"] = k.astype(float)
                rows += pool.map(score, part)
                print(name, a, len(rows), f"{time.perf_counter() - t0:.0f} s", flush=True)
    f = lambda k, m: np.array([r[k] for r, ok in zip(rows, m) if ok])
    cls, vis = (np.array([r[k] for r in rows]) for k in ("cls", "vis"))
    res = {"step": ck["step"], "rows": rows, "median_rms_nm": {}, "mean_rms_nm": {}}
    for c, label in enumerate(NAMES, 1):
        m = (cls == c) & (vis > .3)
        for stat, fn in (("median", np.median), ("mean", np.mean)):
            res[f"{stat}_rms_nm"][label] = {"n": int(m.sum())} | {k: float(fn(f(k, m))) for k in ("raw", "nominal", "network", "true")}
        res["median_rms_nm"][label]["share_network_better_than_raw"] = float(np.mean(f("network", m) < f("raw", m)))
        print(label, {k: (round(v, 2)) for k, v in res["median_rms_nm"][label].items()},
              "mean", {k: round(v, 2) for k, v in res["mean_rms_nm"][label].items()})
    res["table"] = {}
    rng = np.random.default_rng(0)
    for c, label in enumerate(NAMES, 1):                # medians over scans with 95 % ranges (resampled scans)
        m = (cls == c) & (vis > .3)
        pick = rng.integers(0, m.sum(), (4000, m.sum()))
        t = res["table"][label] = {"n": int(m.sum())}
        for k in ("tip_rms_nominal", "tip_rms", "raw", "network", "true"):
            v = f(k, m)
            t[k] = [float(np.median(v)), *map(float, np.percentile(np.median(v[pick], 1), [2.5, 97.5]))]
        for k, a, b in (("tip_gain", "tip_rms", "tip_rms_nominal"), ("image_gain", "network", "raw")):
            v = f(a, m) - f(b, m)
            t[k] = [float(np.median(v)), *map(float, np.percentile(np.median(v[pick], 1), [2.5, 97.5]))]
        print("TABLE", label, t["n"], {k: [round(x, 2) for x in v] for k, v in t.items() if k != "n"})
    rel, rec = (np.array([r[k] for r in rows]) for k in ("relief", "recess"))
    for label, m in (("second apex cannot reach", rel <= rec + .3), ("reaches, relief < 10 nm", (rel > rec + .3) & (rel < 10)),
                     ("reaches, relief >= 10 nm", (rel > rec + .3) & (rel >= 10)),
                     *((f"visible, {k}", (vis > .3) & np.array([r["kind"] == k for r in rows])) for k in sorted({r["kind"] for r in rows}))):
        m = m & (cls == 3)
        if m.sum():
            print(f"double tip | {label}: n {m.sum()}, map error {f('map_error', m).mean():.2f}, nominal {f('map_error_nominal', m).mean():.2f}")
    Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
    # call time
    x1 = np.random.default_rng(0).standard_normal((2, 2, 128, 512)).astype(np.float32)
    g, p = torch.from_numpy(x1).cuda(), torch.ones(2).cuda()
    with torch.inference_mode():
        for k in range(30):
            if k == 10:
                torch.cuda.synchronize(); t = time.perf_counter()
            net(g, p)["kernel"].cpu()
    print(f"GPU call (2 windows) {(time.perf_counter() - t) / 20 * 1000:.0f} ms")
    est = TipEstimator(checkpoint)
    est.run(x1, 1.0); t = time.perf_counter()
    for _ in range(10):
        est.run(x1, 1.0)
    print(f"CPU call (2 windows, 4 threads) {(time.perf_counter() - t) / 10 * 1000:.0f} ms")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 600)
