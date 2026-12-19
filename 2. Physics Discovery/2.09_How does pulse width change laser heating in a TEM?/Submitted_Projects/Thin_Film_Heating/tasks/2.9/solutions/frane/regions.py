"""One labelled region from each movie at 9.2 mW (frame 78), with the fringe spacing measured there and, as a control, in the same box at 0 mW (frame 0).
python regions.py <folder with nn1c00571_si_002.mp4 and _003.mp4> <out.png>      needs ffmpeg, numpy, pillow, matplotlib
Spacing = strongest peak of the box's power spectrum after dividing by the average at that radius. Scale from the bar drawn in the movie (about 1 % error)."""
import json, subprocess, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D, OUT = sys.argv[1:3]; N = 678
def frame(f, n): return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f"{D}/{f}", "-vf", f"select=eq(n\\,{n})", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout, np.uint8).reshape(N, N).astype(float)
def bar(im):                                                                       # longest white run in the lowest 60 rows
    best = 0
    for r in im[-60:]:
        k = 0
        for v in r > 235: k = k + 1 if v else 0; best = max(best, k)
    return best
def spacing(im, box, nm, lo, hi):
    x, y, w = box; c = im[y:y + w, x:x + w]; c = (c - c.mean()) * np.outer(np.hanning(w), np.hanning(w)); n = 1024; F = np.abs(np.fft.fft2(c, (n, n))) ** 2; k = np.fft.fftfreq(n, nm); R = np.hypot(k[:, None], k)
    b = (R / (1 / (w * nm))).astype(int); m = np.bincount(b.ravel(), F.ravel()) / np.bincount(b.ravel()); q = np.where((R > 1 / hi) & (R < 1 / lo), F / m[b], 0); i, j = np.unravel_index(q.argmax(), q.shape); return 1 / R[i, j], q.max()
def across(im, p0, p1, nm, half=5):
    """Dark lines along p0 -> p1, averaged over a strip 2 * half + 1 pixels wide: positions in nm."""
    from scipy.ndimage import gaussian_filter1d, map_coordinates
    p0, p1 = np.array(p0, float), np.array(p1, float); L = np.hypot(*(p1 - p0)); u = (p1 - p0) / L; v = np.array([-u[1], u[0]]); t = np.arange(0, L, .25); o = np.arange(-half, half + 1)
    X = p0[0] + t[:, None] * u[0] + o * v[0]; Y = p0[1] + t[:, None] * u[1] + o * v[1]; q = gaussian_filter1d(map_coordinates(im, [Y, X], order=1).mean(1), 8)
    i = np.flatnonzero((q[1:-1] < q[:-2]) & (q[1:-1] < q[2:]) & (q[1:-1] < q.mean())) + 1; return (t[i] * nm).round(2).tolist()
LINE = ((508, 283), (568, 226))                                                    # across the three parallel dark lines on graphene, picked by eye
CASES = [("nn1c00571_si_002.mp4", "Graphene", 5, (420, 170, 150), .5, 1.1, "curved fringes, absent at 0 mW"), ("nn1c00571_si_003.mp4", "MoSe2", 10, (450, 60, 150), .2, .45, "lattice fringes, also present at 0 mW")]
fig, ax = plt.subplots(2, 3, figsize=(11, 7.4)); res = {}
for r, (f, name, bar_nm, box, lo, hi, what) in enumerate(CASES):
    a0, a1 = frame(f, 0), frame(f, 78); nm = bar_nm / bar(a1); s1, p1 = spacing(a1, box, nm, lo, hi); s0, p0 = spacing(a0, box, nm, lo, hi); x, y, w = box
    res[name] = dict(frame=78, box_px=box, box_nm=round(w * nm, 1), nm_per_px=round(nm, 4), spacing_nm_at_9_2mW=round(s1, 3), peak_over_background_9_2mW=round(p1, 1), same_box_0mW_spacing_nm=round(s0, 3), peak_over_background_0mW=round(p0, 1))
    if r == 0:
        d1, d0 = across(a1, *LINE, nm), across(a0, *LINE, nm); res[name] = dict(frame=78, box_px=box, box_nm=round(w * nm, 1), nm_per_px=round(nm, 4), line_px=LINE, dark_lines_nm_9_2mW=d1, spacings_nm_9_2mW=np.diff(d1).round(2).tolist(), dark_lines_nm_0mW=d0); s1 = np.diff(d1).mean()
        ax[r, 2].plot([LINE[0][0] - x, LINE[1][0] - x], [LINE[0][1] - y, LINE[1][1] - y], color="#eda100", lw=2)
    ax[r, 0].imshow(a0, cmap="gray"); ax[r, 0].set_title(f"{name}, 0 mW (frame 0)"); ax[r, 1].imshow(a1, cmap="gray"); ax[r, 1].set_title(f"{name}, 9.2 mW (frame 78)")
    for k in (0, 1): ax[r, k].add_patch(plt.Rectangle((x, y), w, w, fill=False, ec="#eda100", lw=2))
    ax[r, 2].imshow(a1[y:y + w, x:x + w], cmap="gray"); ax[r, 2].set_title(f"Box, {w * nm:.1f} nm wide: {s1:.2f} nm spacing\n{what}", fontsize=10)
for x in ax.flat: x.axis("off")
fig.text(.5, .008, "Movies S1 and S2: Liu et al., ACS Nano 15 (2021) 8638, CC BY-NC 4.0; boxes and measurements added.", ha="center", fontsize=8); fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(OUT, dpi=130)
json.dump(res, open(OUT.rsplit(".", 1)[0] + ".json", "w"), indent=1); print(json.dumps(res, indent=1))
