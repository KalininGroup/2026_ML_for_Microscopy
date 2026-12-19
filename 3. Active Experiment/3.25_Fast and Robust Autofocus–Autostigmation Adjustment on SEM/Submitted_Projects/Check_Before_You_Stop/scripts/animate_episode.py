"""Animate one episode: plain line search vs line search + verified stop (strict).
Usage: python scripts/animate_episode.py [--volume vol_23] [--start z,x,y]
Output: results/figures/episode_<volume>.gif (+ _last.png)"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from baselines.episode import Episode, LeftArea, OutOfFrames  # noqa: E402
from baselines.methods import METHODS  # noqa: E402

BASE, OURS = "quadratic_line_search", "quadratic_line_search_verified_strict"
PARAMS = {"measure": "polar_total", "offsets": (-2, 2)}  # setting chosen in all 12 folds
OURS_PARAMS = dict(PARAMS, v_measures=("polar_total", "polar_total"), v_budget_stop=True, v_strict=True)
DATA = REPO / "data" / "sem_fastgym_v1"

def get_table(vid):
    from baselines.tables import load_table
    return load_table(vid)

def run(method, params, table, start, budget):
    ep = Episode(table, start, budget, accounting="steps")
    log = [ep.pos]; orig = ep.acquire
    def acquire(pos):
        free = getattr(ep, "_start_unread", False) and ep.clip(pos) == ep.start
        key = orig(pos)
        if not free:
            log.append(key)
        return key
    ep.acquire = acquire
    try:
        final = ep.clip(METHODS[method]["fn"](ep, params, np.random.default_rng(0)))
        outcome = "success" if final == ep.center else "wrong_stop"
    except OutOfFrames:
        final, outcome = ep.pos, "truncated"
    except LeftArea as exc:
        final, outcome = tuple(exc.pos), "left_area"
    return log, final, outcome, ep.center

def dist(p, c):
    return int(sum(abs(a - b) for a, b in zip(p, c)))

def image_at(vid, table, key):
    n = [len(table["z_vals"]), len(table["x_vals"]), len(table["y_vals"])]
    if not all(0 <= k < s for k, s in zip(key, n)):
        return None
    z, x, y = (int(table[a][k]) for a, k in zip(("z_vals", "x_vals", "y_vals"), key))
    return cv2.imread(str(DATA / vid / f"img_Z{z}_X{x}_Y{y}.png"), cv2.IMREAD_GRAYSCALE)

def find_example(vols, budget):
    best = None
    for vid in vols:
        t = get_table(vid)
        n = [len(t["z_vals"]), len(t["x_vals"]), len(t["y_vals"])]
        for s in [(z, x, y) for z in range(n[0]) for x in range(n[1]) for y in range(n[2])]:
            lb, fb, ob, c = run(BASE, PARAMS, t, s, budget)
            if ob != "wrong_stop" or dist(fb, c) != 1:
                continue
            lo, fo, oo, _ = run(OURS, OURS_PARAMS, t, s, budget)
            if oo != "success" or lo[: len(lb)] != lb:
                continue
            score = (dist(s, c) >= 4, -len(lo))
            if best is None or score > best[0]:
                best = (score, vid, s)
        if best and best[0][0]:
            print(f"found example in {vid}")
            break
    return best

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume"); ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--fps", type=float, default=2.0); ap.add_argument("--start")
    a = ap.parse_args()
    if a.start and a.volume:
        vid, start = a.volume, tuple(int(v) for v in a.start.split(","))
    else:
        vols = [a.volume] if a.volume else sorted(p.name for p in DATA.iterdir() if p.name.startswith("vol_"))
        found = find_example(vols, a.budget)
        if not found:
            print("No example found. Try another --volume."); return 1
        _, vid, start = found
    t = get_table(vid)
    lb, fb, ob, c = run(BASE, PARAMS, t, start, a.budget)
    lo, fo, oo, _ = run(OURS, OURS_PARAMS, t, start, a.budget)
    print(f"{vid} start {start}: line search {ob} at distance {dist(fb, c)} after {len(lb)} images; verified stop {oo} after {len(lo)} images")
    fig = plt.figure(figsize=(9, 6.2), dpi=110)
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.1], hspace=0.35, wspace=0.08)
    axL, axR, axD = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    blank = np.full((388, 388), 60, np.uint8)
    dL, dR = [dist(k, c) for k in lb], [dist(k, c) for k in lo]
    out = REPO / "results" / "figures"; out.mkdir(parents=True, exist_ok=True)
    gif = out / f"episode_{vid}.gif"; writer = PillowWriter(fps=a.fps)
    with writer.saving(fig, str(gif), dpi=80):
        for f in range(len(lo) + 3):
            for ax, log, final, outcome, title in ((axL, lb, fb, ob, "Line search"), (axR, lo, fo, oo, "Line search + verified stop (ours)")):
                ax.clear(); ax.axis("off")
                i = min(f, len(log) - 1); done = f >= len(log)
                img = image_at(vid, t, final if done else log[i])
                ax.imshow(blank if img is None else img, cmap="gray", vmin=0, vmax=255)
                if done:
                    ok = outcome == "success"
                    msg = "STOP at optimum" if ok else (f"ran out of steps, {dist(final, c)} step(s) off" if outcome == "truncated" else f"STOP {dist(final, c)} step(s) off")
                    ax.set_title(f"{title}\n{msg}", fontsize=11, color="#008a17" if ok else "#c0392b")
                else:
                    phase = "verifying neighbours" if (log is lo and i >= len(lb)) else "searching"
                    ax.set_title(f"{title}\nimage {i + 1}: {phase}", fontsize=11)
            axD.clear(); k = min(f + 1, len(lo)); kl = min(f + 1, len(lb))
            axD.plot(range(1, k + 1), dR[:k], color="#257de0", lw=2.5, marker="o", ms=3, label="Ours")
            axD.plot(range(1, kl + 1), dL[:kl], color="#00b894", lw=1.5, ls="--", marker="o", ms=3, label="Line search (same path until it stops)")
            axD.axhline(0, color="#666666", lw=0.8, ls=":")
            axD.set_xlim(0.5, len(lo) + 0.5); axD.set_ylim(-0.3, max(dR + dL) + 0.5)
            axD.set_xlabel("Images acquired"); axD.set_ylabel("Steps from\noptimum")
            axD.legend(frameon=False, fontsize=8, loc="upper right"); axD.spines[["top", "right"]].set_visible(False)
            fig.suptitle(f"SEM-FASTGym {vid} (distance to optimum shown for display only)", fontsize=9, color="#666666")
            writer.grab_frame()
    fig.savefig(out / f"episode_{vid}_last.png", dpi=150)
    print(f"wrote {gif}"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
