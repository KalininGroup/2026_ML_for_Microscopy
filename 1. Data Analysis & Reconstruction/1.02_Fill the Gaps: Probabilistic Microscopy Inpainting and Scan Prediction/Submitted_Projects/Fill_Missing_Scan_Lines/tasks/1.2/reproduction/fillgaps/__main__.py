"""Command line:  python -m fillgaps <command> ...

  reconstruct  fill the missing pixels of one image (mask: True / non-zero = missing)
  replay       scan a chronological list of frames with a row schedule at a fixed line budget
  methods      list reconstruction methods, schedules and replay reconstructors
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _read(path):
    from . import data
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p).astype(np.float64)
    return data.gray(data.read_raw_path(p))


def _mask(path, shape):
    p = Path(path)
    m = np.load(p) if p.suffix == ".npy" else np.asarray(__import__("PIL.Image", fromlist=["x"]).open(p))
    m = (m[..., 0] if m.ndim == 3 else m) != 0
    assert m.shape == shape, f"mask {m.shape} vs image {shape}"
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m fillgaps", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reconstruct")
    r.add_argument("image")
    r.add_argument("mask", help=".npy bool or image; True / non-zero = missing")
    r.add_argument("--method", default="unet")
    r.add_argument("--out", required=True, help="output directory: recon.npy, std.npy (calibrated per-pixel std)")
    r.add_argument("--truth", action="store_true", help="the image is complete: also score with the organizer evaluator")
    q = sub.add_parser("replay")
    q.add_argument("frames", nargs="+", help="frames in chronological order (complete frames; only the chosen rows are read)")
    q.add_argument("--fraction", type=float, required=True, help="fraction of lines measured in every frame")
    q.add_argument("--policy", default="adaptive")
    q.add_argument("--recon", default="structured")
    q.add_argument("--out", required=True)
    sub.add_parser("methods")
    a = ap.parse_args(argv)

    from . import masks, methods, metrics, registry, replay as RP, uncertainty as U
    if a.cmd == "methods":
        print(json.dumps(dict(reconstruct=sorted(methods.RAW), replay_reconstructors=sorted(registry.RECONS),
                              schedules=list(registry.FIXED) + ["adaptive", "adaptive_hedged"], adaptive_parameters=registry.adaptive_params(),
                              adaptive_hedged_parameters=registry.adaptive_params(registry.POLICY_HEDGED_JSON)), indent=1))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "reconstruct":
        g = _read(a.image)
        m = _mask(a.mask, g.shape)
        rec, std = methods.get(a.method)(np.where(m, np.nan, g), m)
        assert np.array_equal(rec[~m], g[~m])
        np.save(out / "recon.npy", rec)
        np.save(out / "std.npy", std)
        info = dict(image=a.image, method=a.method, missing_fraction=float(m.mean()))
        if a.truth:
            info["organizer_metrics"] = metrics.score(g, rec, m, std)
        (out / "info.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info, indent=1))
        return
    frames = [_read(f) for f in a.frames]
    sc = RP.Scanner(frames[0].shape, a.fraction, registry.policy_factory(a.policy)(None), registry.RECONS[a.recon]())
    cal = registry.replay_calibrator(methods.calibrators(), a.recon, a.policy)
    log = []
    for t, (X, name) in enumerate(zip(frames, a.frames)):
        rows = sc.next_rows(name)
        rec, std = sc.submit(X[rows])
        mask = masks.rows_mask(X.shape, rows)
        std = U.floor_std(std, np.where(mask, 0.0, rec), mask)
        std = cal.apply(std, mask) if cal is not None else np.where(mask, std, 0.0)
        np.savez_compressed(out / f"frame_{t:04d}.npz", rows=rows, recon=rec, std=std)
        s = metrics.score(X, rec, mask, std)
        log.append(dict(t=t, frame=name, rows=rows.tolist(), rows_measured=len(rows), rows_total=X.shape[0],
                        **{k: s[k] for k in ("PSNR", "SSIM", "Pearson", "MSE", "coverage_90", "width_90", "changed_observed")}))
        print(f"frame {t}: {len(rows)}/{X.shape[0]} rows, PSNR {s['PSNR']:.2f} dB, SSIM {s['SSIM']:.4f}")
    (out / "replay.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    sys.exit(main())
