"""Downsampling test: shrink the four 3.38 nm images to 5.51 nm pixels
(linear interpolation with anti-aliasing), shrink the mask the same way,
re-run the frozen pipeline (rule b, and rule a for comparison).
If the median rises to ~135 nm (the real 5.51 nm group), the gap between
the pixel-size groups comes from the method + pixel size, not the tissue.
"""
import numpy as np
from skimage.transform import rescale

import separation as sep
from profile_all import CASES, load

TARGET = 5.51
rng = np.random.default_rng(0)


def boot_ci(x, n=2000):
    b = np.median(rng.choice(x, (n, len(x))), axis=1)
    return np.percentile(b, [2.5, 97.5])


def main():
    cases = [c for c in CASES if c[0] in ("TEM 17", "TEM 26", "TEM 44", "TEM 46")]
    out = {"a": {"orig": [], "down": []}, "b": {"orig": [], "down": []}}
    print(f"{'image':7s} {'rule':4s} | {'original 3.38':>22s} | {'downsampled to 5.51':>22s}")
    for name, annot, clean in cases:
        mask, img, _, px = load(annot, clean)
        f = px / TARGET
        img_d = np.clip(np.round(rescale(img, f, order=1, anti_aliasing=True,
                                         preserve_range=True)), 0, 255)
        mask_d = rescale(mask.astype(float), f, order=1, anti_aliasing=False) > 0.5
        px_d = px / f
        for rule in ("a", "b"):
            sep.RULE = rule
            r0, *_ = sep.analyse_arrays(name, img, mask, px)
            r1, *_ = sep.analyse_arrays(name, img_d, mask_d, px_d)
            s0 = np.array([r["sep"] for r in r0 if r["readable"]])
            s1 = np.array([r["sep"] for r in r1 if r["readable"]])
            out[rule]["orig"].append(s0)
            out[rule]["down"].append(s1)
            print(f"{name:7s} {rule:4s} | {np.median(s0):6.1f} ({100*len(s0)/len(r0):3.0f}% read)   | "
                  f"{np.median(s1):6.1f} ({100*len(s1)/len(r1):3.0f}% read)  px {px_d:.2f}")
    print()
    for rule in ("a", "b"):
        a = np.concatenate(out[rule]["orig"])
        b = np.concatenate(out[rule]["down"])
        ca, cb = boot_ci(a), boot_ci(b)
        print(f"rule ({rule}) pooled 4 images: original {np.median(a):.1f} [{ca[0]:.1f}-{ca[1]:.1f}] "
              f"(n={len(a)})  ->  downsampled {np.median(b):.1f} [{cb[0]:.1f}-{cb[1]:.1f}] (n={len(b)})")
    print("reference, real 5.51 nm group: rule (b) 134.7 [129.0-140.7], rule (a) 153.2")


if __name__ == "__main__":
    main()
