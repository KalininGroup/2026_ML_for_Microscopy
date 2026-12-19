"""Oriented profile stack ("straightened membrane") and image crops.

No widths are measured here. Uses the same 200 points, directions and
discard rules as profile_check.py, on the CLEAN image of Os80_IIb_05.

Orientation rule: one side per continuous piece of the mask centre line. Each profile votes
for the side with the higher background (median of the outer 50 nm); the majority side of its
piece is on the LEFT (negative nm) for every profile of that piece (same rule as app/core.py).
"""
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from profile_check import (OUT, load, trace_segments, pick_points, run_profiles)

CROP_NM = 2000
UPSCALE = 4  # each image pixel -> 4x4 output pixels, nearest neighbour


def piece_signs(rows, picks, segments):
    """Returns (sg, sg_old): -1 where a profile is mirrored, per piece and per profile.
    The sign of the normal from run_profiles is arbitrary, so the vote is taken on the side of
    the piece (relative to its tangent) on which the background is brighter."""
    old = np.array([-1.0 if r["bg_right"] > r["bg_left"] else 1.0 for r in rows])
    side = np.ones(len(rows))
    for i, (r, (si, j)) in enumerate(zip(rows, picks)):
        path = segments[si]
        tr, tc = path[min(j + 15, len(path) - 1)] - path[max(j - 15, 0)]
        side[i] = 1.0 if old[i] * (tc * r["normal_r"] - tr * r["normal_c"]) >= 0 else -1.0
    piece = np.array([si for si, _ in picks])
    majority = {si: 1.0 if side[piece == si].sum() >= 0 else -1.0 for si in np.unique(piece)}
    sg = np.where(side == np.array([majority[si] for si in piece]), old, -old)
    return sg, old


def oriented_stack(rows, profs, picks, segments):
    sg, _ = piece_signs(rows, picks, segments)
    out = profs.copy()
    out[sg < 0] = profs[sg < 0, ::-1]
    return out, sg < 0


def save_montage(stack, t_nm, mw, title, path):
    order = np.argsort(mw)
    vmin, vmax = np.percentile(stack, [1, 99])
    dt = t_nm[1] - t_nm[0]
    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(stack[order], cmap="gray", interpolation="none", aspect="auto",
                   vmin=vmin, vmax=vmax,
                   extent=[t_nm[0] - dt / 2, t_nm[-1] + dt / 2, len(order) - 0.5, -0.5])
    ax.axvline(0, color="tab:red", lw=0.6, ls=":")
    ax.set_xlabel("position across membrane (nm); higher-background side on the left")
    ax.set_ylabel("profile, sorted by mask width (narrowest at top)")
    yt = np.linspace(0, len(order) - 1, 6).astype(int)
    ax.set_yticks(yt, [f"{i}\n({mw[order][i]:.0f} nm)" for i in yt], fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="grey level", shrink=0.7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_summary(stack, t_nm, mw, title, path):
    mean, med = stack.mean(0), np.median(stack, 0)
    q25, q75 = np.percentile(stack, [25, 75], axis=0)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.fill_between(t_nm, q25, q75, color="0.8", label="25-75% band")
    ax.plot(t_nm, mean, color="k", lw=2, label="mean")
    ax.plot(t_nm, med, color="tab:blue", lw=2, ls="--", label="median")
    hw = np.median(mw) / 2
    ax.axvspan(-hw, hw, color="tab:orange", alpha=0.12, label="median mask (brush) width")
    ax.axvline(0, color="0.3", ls=":", lw=1)
    ax.set_xlabel("position across membrane (nm); higher-background side on the left")
    ax.set_ylabel("grey level")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return mean, med, q25, q75


def pick_far_points(cands, n, half):
    """Greedy farthest-point choice among candidate (row, col) points."""
    H = W = 2048
    c = np.array([p for p in cands
                  if half <= p[0] < H - half and half <= p[1] < W - half])
    chosen = [0]
    d = np.hypot(*(c - c[0]).T)
    for _ in range(n - 1):
        k = int(np.argmax(d))
        chosen.append(k)
        d = np.minimum(d, np.hypot(*(c - c[k]).T))
    return c[chosen], d.max()


def save_crops(img, mask, centres, px):
    half = int(round(CROP_NM / px / 2))
    k = np.ones((UPSCALE, UPSCALE))
    info = []
    for i, (r, c) in enumerate(centres, 1):
        sl = (slice(r - half, r + half), slice(c - half, c + half))
        g = np.clip(img[sl], 0, 255).astype(np.uint8)   # fixed 0-255, no stretch
        big = np.kron(g, k).astype(np.uint8)
        rgb = np.repeat(big[..., None], 3, axis=2)
        plt.imsave(OUT / f"crop_{i:02d}_plain.png", rgb)
        m4 = np.kron(mask[sl].astype(np.uint8), k).astype(bool)
        edge = m4 & ~ndi.binary_erosion(m4)              # 1 output pixel wide
        rgb2 = rgb.copy()
        rgb2[edge] = (255, 0, 0)
        plt.imsave(OUT / f"crop_{i:02d}_mask.png", rgb2)
        info.append((i, r, c))
    return half, info


def main():
    mask, _, img_clean, px = load()
    img = img_clean
    skel = skeletonize(mask)
    segments, _ = trace_segments(skel)
    picks, _ = pick_points(segments, mask.shape)
    dist = ndi.distance_transform_edt(mask)
    rows, profs, t_nm = run_profiles(img, mask, px, segments, picks, dist)

    used = np.array([r["reason"] == "" for r in rows])
    mw = np.array([r["mask_width_nm"] for r in rows])
    stack, flipped = oriented_stack(rows, profs, picks, segments)
    print("orientation rule: one side per centre-line piece, majority of the brighter "
          "background (median of outer 50 nm) on the left")
    print(f"flipped: {flipped[used].sum()} of {used.sum()} used profiles "
          f"({flipped.sum()} of all 200)")

    s_used = stack[used]
    save_montage(s_used, t_nm, mw[used],
                 f"Straightened membrane, {used.sum()} used profiles (clean image)",
                 OUT / "straightened.png")
    mean, med, q25, q75 = save_summary(
        s_used, t_nm, mw[used],
        f"Oriented profiles, {used.sum()} used: mean, median, 25-75%",
        OUT / "straightened_profile.png")
    # extra: all 200, so the discard rules (which favour profiles with a dip)
    # cannot shape what we see
    save_montage(stack, t_nm, mw, "Straightened membrane, all 200 profiles (clean image)",
                 OUT / "straightened_all200.png")
    save_summary(stack, t_nm, mw, "Oriented profiles, all 200: mean, median, 25-75%",
                 OUT / "straightened_profile_all200.png")

    with open(OUT / "straightened_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pos_nm", "mean", "median", "q25", "q75"])
        for row in zip(t_nm, mean, med, q25, q75):
            w.writerow([f"{v:.3f}" for v in row])
    np.save(OUT / "straightened_stack.npy", stack)  # all 200, oriented

    # a few numbers to describe the oriented mean profile
    def at(x):
        return mean[np.argmin(np.abs(t_nm - x))]
    print("oriented mean profile (used) at -300/-150/-70/0/+70/+150/+300 nm: " +
          " / ".join(f"{at(x):.0f}" for x in (-300, -150, -70, 0, 70, 150, 300)))
    imin = np.argmin(mean[(t_nm > -250) & (t_nm < 250)])
    tt = t_nm[(t_nm > -250) & (t_nm < 250)]
    print(f"darkest point of oriented mean within +/-250 nm: {tt[imin]:.0f} nm")

    # crops: 6 well-separated points from the 200 centre-line points
    cands = [tuple(segments[si][j]) for si, j in picks]
    half = int(round(CROP_NM / px / 2))
    centres, _ = pick_far_points(cands, 6, half)
    half, info = save_crops(img, mask, centres, px)
    dmin = min(np.hypot(*(centres[a] - centres[b]))
               for a in range(6) for b in range(a + 1, 6))
    print(f"\ncrops: {2*half} x {2*half} image px = {2*half*px:.0f} nm, "
          f"saved at x{UPSCALE} nearest-neighbour ({2*half*UPSCALE} px PNG); "
          f"1 image px = {UPSCALE}x{UPSCALE} PNG px = {px:.2f} nm")
    print(f"minimum distance between crop centres: {dmin:.0f} px")
    with open(OUT / "crops_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["crop", "row_centre", "col_centre", "row0", "col0", "size_px"])
        for i, r, c in info:
            w.writerow([f"{i:02d}", r, c, r - half, c - half, 2 * half])
            print(f"  crop_{i:02d}: centre row {r}, col {c}")


if __name__ == "__main__":
    main()
