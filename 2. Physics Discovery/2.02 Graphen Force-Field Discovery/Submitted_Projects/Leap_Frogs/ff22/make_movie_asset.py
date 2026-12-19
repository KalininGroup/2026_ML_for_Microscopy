"""The 50-frame HAADF movie as a small MP4 for the notebook: raw frames (percentile-scaled), Si atoms of the given
coordinates circled, frame counter and scale bar. -> ../notebooks/assets/movie.mp4"""
import os, subprocess, tempfile, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import load, PX
S, F = load(); out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks", "assets", "movie.mp4")
lo, hi = np.percentile(S, [1, 99.7])
tmp = tempfile.mkdtemp()
for t in range(len(S)):
    fig = plt.figure(figsize=(5.12, 5.12), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(np.clip((S[t] - lo) / (hi - lo), 0, 1), cmap="gray", interpolation="nearest")
    si = F[t][F[t][:, 2] == 1]
    ax.scatter(si[:, 1], si[:, 0], s=170, facecolors="none", edgecolors="#f2a600", linewidths=1.4)
    ax.text(10, 22, f"frame {t + 1:2d} / {len(S)}   ({t * 33.5 / 60:4.1f} min)", color="white", fontsize=11, family="monospace")
    L = 10 / PX; ax.plot([500 - L, 500], [495, 495], color="white", lw=3); ax.text(500 - L / 2, 485, "1 nm", color="white", ha="center", fontsize=10)
    fig.savefig(os.path.join(tmp, f"f{t:03d}.png")); plt.close(fig)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "4", "-i", os.path.join(tmp, "f%03d.png"), "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-vf", "scale=448:448", "-crf", "31", "-preset", "slow", "-movflags", "+faststart", out], check=True)
print(out, os.path.getsize(out) // 1024, "kB")
