"""Run a synthetic example, test a matrix of your own or audit the tables."""

import argparse
from pathlib import Path

import numpy as np

from afm.benchmark import compare, fourier
from afm.evidence import verify
from afm.example import settings, surface
from afm.metrics import errors, passed


def demo(x, out, seed=114, neural=False):
    if (
        x.ndim != 2
        or len(x) < 513
        or x.shape[1] < 12
        or x.shape[1] % 2
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            "Supply at least 513 finite rows of equal even length (12 or more columns)."
        )
    out.mkdir(parents=True, exist_ok=True)
    ids = np.random.default_rng(seed).permutation(len(x))
    pilots, test = x[ids[:512]], x[ids[512:]]
    print(
        "512 training curves,",
        len(test),
        "held out. Complete training curves for sampling comparison.",
    )
    for k in (x.shape[1] // 2, x.shape[1] // 3, x.shape[1] // 5):
        for name, cols, p, e in compare(pilots, test, k):
            print(
                f"{name:9} {k:3} kept, {100 * passed(e).mean():6.2f}% within limits, late minimum MAE {e[:, 3].mean():.4f} nN"
            )
            np.savez_compressed(
                out / f"{name}-{k}.npz",
                rows=ids[512:],
                positions=cols,
                reconstructed=p,
                errors=e,
            )
    print(
        "Fourier, half kept, mean over offsets: %.2f%%"
        % (50 * sum(fourier(test, s) for s in [0, 1]))
    )
    if neural:
        if x.shape[1] != 150:
            raise ValueError("Within-scan neural controls require 150 columns.")
        from afm.baselines import compare as networks

        for name, start, score in networks(pilots, test):
            print(f"{name} offset {start}: {100 * score:.2f}%")
    if x.shape[1] <= 256 and len(x) >= 1024:
        from afm.compression import decode, encode, read

        pkt = encode(x, ids[:512])
        restored = decode(pkt, len(x))
        if not passed(errors(x, restored)).all():
            raise ValueError("Decoder check failed")
        (out / "packet.npz").write_bytes(pkt)
        print(
            "Incomplete pilots, including training rows in storage. Float32 force bytes:",
            x.nbytes,
            "packet bytes:",
            len(pkt),
            "full rows:",
            len(read(pkt)["ix"]),
        )


def transfer():
    from afm.transfer import held_out

    scans = {}
    for h, n in [(20, 150), (40, 74), (60, 50), (80, 38)]:
        z, y = surface(36, n, h)
        scans[h] = (y, settings(h, n, z))
    print("Simulation only. 60 kHz held out. Success percentages:")
    print(held_out(scans, 60))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-results", action="store_true")
    mode.add_argument("--demo", action="store_true")
    mode.add_argument(
        "--input",
        type=Path,
        help="Headerless CSV. Each row is one full force cycle in nN.",
    )
    mode.add_argument("--transfer", action="store_true")
    parser.add_argument(
        "--neural",
        action="store_true",
        help="Also fit the two within-scan neural controls.",
    )
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.neural or args.transfer:
        import torch

        torch.set_num_threads(2)
    if args.verify_results:
        verify()
    elif args.transfer:
        transfer()
    else:
        if args.demo:
            print(
                "Simulated force curves. These numbers are separate from the AFM measurements."
            )
            z, x = surface(64)
        else:
            x = np.loadtxt(args.input, delimiter=",", dtype="f", ndmin=2)
        demo(x, args.out, neural=args.neural)
        if args.demo:
            from afm.viewer import write_viewer

            print(
                "Open the interactive simulation in your browser",
                write_viewer(args.out, z, x).resolve(),
            )
