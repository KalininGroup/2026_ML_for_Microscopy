"""Track T: is the 1 nm gap of t7 a scale effect? Saved t7 weights on the SAME real separable 1 nm windows, binned (supervisor
2026-12-16 15:52, step 1; no training).

    conda run -n microhack --no-capture-output python scratches/t8_binned.py

Per 1 nm window (scan line L, columns c0..c0+511 of t7's real set): the scan is regenerated, trace and retrace are averaged over
f x f pixel blocks (f = 5, the trained 5 nm pixel size; f = 4 as a check, a pixel size the network never saw), and a window of
128 binned lines ending at line L // f is cut over the full binned width (1024 // f columns, which covers the original window and
more of the same scan). Each row minus its median, then padded to 512 columns either with zeros or by repeating the binned row
periodically (keeps the direction of the copy); missing lines at the top padded with zeros. Pixel-size input = f nm. The shift label
stays in nm. Unbinned results of the same windows are recomputed alongside.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_synth_double as t5                                         # noqa: E402
import t7_separable as t7                                            # noqa: E402
from copilot.official import datasets                                # noqa: E402


def binned_windows(job):
    scan, rows, factors = job
    name, i = scan.rsplit("_", 1)
    s = datasets.generate(datasets.label(name, int(i)))
    out = {}
    for f in factors:
        n = datasets.N // f * f
        b = [img[:n, :n].astype(np.float64).reshape(n // f, f, n // f, f).mean((1, 3)) for img in (s["height_trace"], s["height_retrace"])]
        H, W = b[0].shape
        for k, L in rows:
            lb = L // f
            top = max(0, lb - 127)
            for pad in ("zeros", "tile"):
                x = np.zeros((2, 128, 512), np.float32)
                for ch in range(2):
                    w = b[ch][top:lb + 1]
                    w = w - np.median(w, axis=1, keepdims=True)
                    if pad == "tile":
                        w = np.tile(w, (1, -(-512 // W)))[:, :512]
                        x[ch, 128 - len(w):, :] = w
                    else:
                        x[ch, 128 - len(w):, (512 - W) // 2:(512 - W) // 2 + W] = w
                out[(f, pad, k)] = x
    return out


def hits(net, x, px, du, dv):
    lo = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo.append(net(x[i:i + 64].to(t5.DEV).float(), px[i:i + 64].to(t5.DEV))[0].float().cpu())
    a = torch.cat(lo).argmax(1)
    pu, pv = (a % t5.NX - t5.NX // 2) * t5.BIN, (a // t5.NX - t5.NY // 2) * t5.BIN
    return (torch.hypot(pu - du, pv - dv) <= 5).numpy(), (torch.hypot(pu + du, pv + dv) <= 5).numpy()


if __name__ == "__main__":
    real, info = t7.real_eval(["tune", "tune_sparse", "train", "train_sparse"])
    assert info["windows"] == 1081, info
    one = np.flatnonzero((real["px"] == 1.0).numpy())
    net = t5.Net().to(t5.DEV)
    net.load_state_dict(torch.load(t5.RUNS / "t7_separable.pt", weights_only=True)["model"]); net.eval()
    FACT = (5, 4)
    jobs = {}
    for k in one:
        jobs.setdefault(real["scan"][k], []).append((int(k), int(real["line"][k])))
    wins = {}
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(binned_windows, [(s, rows, FACT) for s, rows in jobs.items()]):
            wins.update(r)
    du, dv, cat = real["du"][one], real["dv"][one], real["cat"][one]
    res = {"windows": len(one), "scans": len(jobs)}
    h, m = hits(net, real["x"][one], real["px"][one], du, dv)
    variants = {"unbinned (as in t7)": (h, m)}
    for f in FACT:
        for pad in ("zeros", "tile"):
            x = torch.from_numpy(np.stack([wins[(f, pad, int(k))] for k in one]))
            variants[f"binned {f}x{f}, padded with {pad}"] = hits(net, x, torch.full((len(one),), float(f)), du, dv)
    for name, (h, m) in variants.items():
        row = {"within_5nm": float(h.mean()), "mirrored": float(m.mean())}
        row["per_scene"] = {c: {"n": int((cat == c).sum()), "within_5nm": float(h[cat == c].mean()), "mirrored": float(m[cat == c].mean())}
                            for c in t7.THIN if (cat == c).any()}
        res[name] = row
        print(f"{name}: within 5 nm {row['within_5nm']:.0%}, mirrored {row['mirrored']:.0%} | " +
              ", ".join(f"{c} {v['within_5nm']:.0%}/{v['mirrored']:.0%} (n {v['n']})" for c, v in row["per_scene"].items()), flush=True)
    (t5.ROOT / "results/track_t/t8_binned.json").write_text(json.dumps(res, indent=1))
