"""Animated clip: the trust-driven agent acquiring frames on the digital twin (1920x1080, silent).

Output: out/agent_anim.mp4 and the per-step data in out/agent_anim.csv.
"""

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio_ffmpeg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import twin_agent as AG  # noqa: E402
import twin_study as T  # noqa: E402
from atoms_challenge.metrics import match_coordinates  # noqa: E402
from make_twin_figs import THEMES, ellipse  # noqa: E402

C = THEMES["dark"]
BUILD = HERE / "out"
FPS = 30
TARGET = 0.04
STEPS = list(range(3, 33))
CROP = (112, 112, 30)


def compute(seed=3):
    I0n = T.load_truth_image()
    truth = T.truth_positions(I0n, True)
    F = T.frames(I0n, 1.0, max(STEPS), True, np.random.default_rng(seed))
    states = []
    for k in STEPS:
        r = T.analyse(F[:k])
        pairs, _ = match_coordinates(r["xy"], truth, 1.5)
        e = np.hypot(*(r["xy"][pairs[:, 0]] - truth[pairs[:, 1]]).T)
        states.append({"k": k, "r": r, "pairs": pairs, "img": F[:k].mean(0),
                       "claim_trust": np.quantile(AG.r95_major(r["cov_rep"]), 0.9) * AG.PIXEL_A,
                       "claim_naive": np.quantile(AG.r95_major(r["cov_naive"]), 0.9) * AG.PIXEL_A,
                       "actual": np.quantile(e, 0.95) * AG.PIXEL_A,
                       "within": float((e * AG.PIXEL_A <= TARGET).mean())})
    return states, truth


def draw(st, hist, truth, banner=None):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=C["bg"])
    a1 = fig.add_axes([0.03, 0.12, 0.42, 0.74])
    a2 = fig.add_axes([0.53, 0.16, 0.43, 0.62])
    cx, cy, h = CROP
    a1.imshow(st["img"], cmap="gray")
    a1.set_xlim(cx - h, cx + h); a1.set_ylim(cy + h, cy - h); a1.set_axis_off()
    r = st["r"]
    S = 10
    sel = np.where((np.abs(r["xy"][:, 0] - cx) < h) & (np.abs(r["xy"][:, 1] - cy) < h))[0]
    for i in sel:
        ellipse(a1, r["xy"][i], r["cov_naive"][i], S, ec=C["orange"], lw=2.0)
        ellipse(a1, r["xy"][i], r["cov_rep"][i], S, ec=C["blue"], lw=2.4)
    for i, j in st["pairs"]:
        if i in sel:
            a1.plot(*(r["xy"][i] + S * (truth[j] - r["xy"][i])), "+", color=C["aqua"], ms=14, mew=2.6)
    a1.set_title("Running mean of frames, 95% error ellipses ×10", color=C["ink"], fontsize=20, loc="left", pad=14)
    a1.text(0, -0.06, "blue: repeat-frame ellipse   orange: single-image ellipse   aqua +: truth offset ×10",
            transform=a1.transAxes, color=C["ink2"], fontsize=14)

    H = pd.DataFrame(hist)
    a2.set_facecolor(C["bg"])
    a2.plot(H.k, H.actual * 100, color=C["aqua"], lw=4, marker="o", ms=6, label="actual (vs truth)")
    a2.plot(H.k, H.claim_trust * 100, color=C["blue"], lw=3, marker="o", ms=5, label="repeat-frame claim (ours)")
    a2.plot(H.k, H.claim_naive * 100, color=C["orange"], lw=3, marker="o", ms=5, label="single-image claim")
    a2.axhline(TARGET * 100, color=C["ink2"], ls="--", lw=1.5)
    a2.text(32.5, TARGET * 100 + 0.2, "target 4 pm", color=C["ink2"], fontsize=14, ha="right", va="bottom")
    a2.set_xlim(2, 33); a2.set_ylim(0, 15)
    a2.set_xlabel("frames acquired (1 count/px each)", color=C["ink"], fontsize=16)
    a2.set_ylabel("95% position-error radius (pm)", color=C["ink"], fontsize=16)
    a2.tick_params(colors=C["ink2"], labelsize=13)
    for s in ("top", "right"):
        a2.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a2.spines[s].set_color(C["ink2"])
    a2.grid(True, color=C["grid"])
    a2.legend(loc="upper right", fontsize=14, frameon=False, labelcolor=C["ink"])
    fig.text(0.53, 0.86, f"frames: {st['k']:>2}     dose: {st['k']} counts/px", color=C["ink"], fontsize=24,
             family="monospace")
    fig.text(0.53, 0.82, f"columns within 4 pm (checked against truth): {100 * st['within']:.0f}%", color=C["aqua"], fontsize=18)
    fig.text(0.03, 0.93, "When to stop imaging: digital twin of SrTiO₃, correlated scan noise",
             color=C["ink"], fontsize=26, fontweight="bold")
    if banner:
        txt, colr = banner
        fig.text(0.5, 0.03, txt, color="#ffffff", fontsize=22, ha="center", fontweight="bold",
                 bbox=dict(facecolor=colr, edgecolor="none", pad=10))
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return buf


def main():
    BUILD.mkdir(exist_ok=True)
    states, truth = compute()
    pd.DataFrame([{k: v for k, v in s.items() if k in ("k", "claim_trust", "claim_naive", "actual", "within")}
                  for s in states]).to_csv(BUILD / "agent_anim.csv", index=False)
    out = BUILD / "agent_anim.mp4"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    hist = []
    naive_stop = next(s["k"] for s in states if s["claim_naive"] <= TARGET)
    trust_stop = next(s["k"] for s in states if s["claim_trust"] <= TARGET)
    for s in states:
        hist.append({k: s[k] for k in ("k", "claim_trust", "claim_naive", "actual")})
        banner, hold = None, 0.35
        if s["k"] == naive_stop:
            banner = (f"Single-image agent stops here and reports success. Only "
                      f"{100 * s['within']:.0f}% of columns are really within 4 pm.", C["orange"])
            hold = 5.0
        if s["k"] == trust_stop:
            banner = (f"Our agent stops at {s['k']} frames: {100 * s['within']:.0f}% of columns within 4 pm.",
                      C["blue"])
            hold = 5.0
        frame = draw(s, hist, truth, banner)
        for _ in range(int(hold * FPS)):
            p.stdin.write(frame.tobytes())
        if s["k"] == trust_stop:
            break
    p.stdin.close()
    p.wait()
    print(out, "naive stop", naive_stop, "trust stop", trust_stop)


if __name__ == "__main__":
    main()
