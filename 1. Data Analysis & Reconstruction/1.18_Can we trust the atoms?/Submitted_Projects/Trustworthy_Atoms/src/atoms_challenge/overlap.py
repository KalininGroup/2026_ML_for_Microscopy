"""Flag likely reused fields of view by translation and intensity-invariant matching."""

import argparse

import numpy as np
from scipy.signal import correlate

from .baseline import validated_image
from .data import read_manifest, read_sample
from .run import write_csv


def matching_crop(first, second, threshold=0.93, peak_margin=0.035):
    """Match a complete smaller footprint inside a larger image, without resampling."""
    first, second = validated_image(first), validated_image(second)
    if first.size > second.size:
        first, second = second, first
    h, w = first.shape
    if min(h, w) < 24 or h > second.shape[0] or w > second.shape[1]:
        return None
    if first.shape == second.shape:
        # A small inset permits translation between captures of the same size.
        inset = max(1, min(h, w) // 12)
        first = first[inset:-inset, inset:-inset]
        h, w = first.shape
    first = first - first.mean()
    second = second - second.mean()
    norm = np.linalg.norm(first)
    if norm < 1e-10:
        return None
    template = np.ones((h, w))
    patch_sum = correlate(second, template, mode="valid", method="fft")
    patch_square_sum = correlate(second**2, template, mode="valid", method="fft")
    variance = np.maximum(0, patch_square_sum - patch_sum**2 / first.size)
    denominator = norm * np.sqrt(variance)
    numerator = correlate(second, first, mode="valid", method="fft")
    scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-10)
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    peak = float(np.clip(scores[y, x], -1, 1))
    # Periodic lattices can have several equally plausible alignments.
    scores[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = -1
    margin = peak - scores.max()
    if peak < threshold or margin < peak_margin:
        return None
    return {"correlation": peak, "peak_margin": float(margin), "offset_y": int(y), "offset_x": int(x)}


def screen(reference, candidate, out):
    left = [(row, read_sample(reference, row)[0]) for row in read_manifest(reference)]
    right = [(row, read_sample(candidate, row)[0]) for row in read_manifest(candidate)]
    hits = []
    for row_a, a in left:
        for row_b, b in right:
            match = matching_crop(a, b)
            if match:
                hits.append({"reference": row_a["image_id"], "candidate": row_b["image_id"], **match})
    if hits:
        write_csv(out, hits)
    else:
        from pathlib import Path
        Path(out).write_text("reference,candidate,correlation,peak_margin,offset_y,offset_x\n")
    return len(hits), len(left) * len(right)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    hits, total = screen(args.reference, args.candidate, args.out)
    print(f"{hits} review candidates from {total} pairs")
