"""Recompute split-half disagreement in radians from the two public minus stacks.
Estimate the carrier on early reference frames alone. No ground-truth phase required.
"""

import json
from pathlib import Path
import sys
import numpy as np
from scipy.fft import rfft2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dm4


def spectrum(frame):
    return rfft2(np.asarray(frame, np.float32), workers=1)


def load(path):
    stacks = {
        name: dm4.image(path / f"stack_{name}_minus.dm4")[0] for name in ("obj", "ref")
    }
    assert all(v.shape == (30, 3838, 3710) for v in stacks.values())
    peaks = []
    for i in [0, 7, 14]:
        x = np.abs(spectrum(stacks["ref"][i]))[:1919]
        x[:20, :20] = 0
        x[:, :3] = 0
        peaks.append(x)
    y, x = map(int, np.unravel_index(np.argmax(sum(peaks)), peaks[0].shape))
    assert y >= 96 and x >= 96
    f = np.arange(-96, 97)
    aperture = (1 + np.cos(np.pi * np.minimum(np.hypot(f[:, None], f) / 64, 1))) / 2

    def wave(frame):
        box = spectrum(frame)[y - 96 : y + 97, x - 96 : x + 97]
        return np.fft.ifft2(np.fft.ifftshift(box * aperture))[39:154, 39:154]

    return (y, x), {
        k: np.stack([wave(frame) for frame in v]) for k, v in stacks.items()
    }


def average(w, align):
    if not align:
        return w.mean(0)
    ref = w[0]
    for _ in range(3):
        offset = np.angle(np.sum(w * ref.conj(), axis=(1, 2)))
        ref = (w * np.exp(-1j * offset[:, None, None])).mean(0)
    return ref


def rms(a, b):
    cross = a * b.conj()
    cross = cross / np.abs(cross)
    return float(np.sqrt(np.mean(np.angle(cross * cross.mean().conj()) ** 2)))


def measure(stacks, start):
    out = {}
    splits = [
        ("plain", 15, range(0, 15, 2)),
        ("aligned", 15, range(0, 15, 2)),
        ("balanced", 14, [0, 3, 4, 7, 8, 11, 12]),
        ("interleaved", 14, range(0, 14, 2)),
        ("block", 14, range(7)),
    ]
    for name, n, a in splits:
        b = sorted(set(range(n)) - set(a))

        def pair(indices):
            return [
                average(stacks[k][start + np.array(indices)], name != "plain")
                for k in ("obj", "ref")
            ]

        left, right = pair(a), pair(b)
        out[name] = dict(
            joint=rms(left[0] * left[1].conj(), right[0] * right[1].conj()),
            object_only=rms(left[0], right[0]),
            reference_only=rms(left[1], right[1]),
        )
    return out


if __name__ == "__main__":
    carrier, stacks = load(Path(sys.argv[1]))
    print(
        json.dumps(
            dict(carrier=carrier, dev=measure(stacks, 0), confirm=measure(stacks, 15)),
            allow_nan=False,
        )
    )
