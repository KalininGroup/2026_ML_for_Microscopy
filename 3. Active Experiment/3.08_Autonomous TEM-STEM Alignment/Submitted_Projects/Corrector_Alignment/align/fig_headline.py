# The summary's headline figure: mean twin score and seeds aligned, by source size, for the four routes.
# Every number is parsed from the result files listed in SRC, so the figure and the logs cannot disagree.
import re, glob
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "align/results/"
F = R + "fixed/"; T = F + "tower/"


def scores(files, pat):
    out = []
    for f in sorted(set(sum((glob.glob(g) for g in files), []))):
        for line in open(f, encoding="utf-8", errors="ignore"):
            m = re.search(pat, line)
            if m:
                out.append((int(m.group(1)), "True" in line or "success" not in line))
    return out


EP = r"seed\s+\d+:\s*score\s+(\d+)\s+success"          # run.py / agent.py episode lines
SRC = {
    ("point", "standard Ronchigram fits"): ([T + "lb_s*.txt"], r"lb seed \d+: score\s+(\d+)"),
    ("point", "+ joint fit"): ([R + "eval_polish_1001-1100.txt"], r"seed\s+\d+\s+score\s+(\d+)"),
    ("0.7", "standard Ronchigram fits"): ([F + "ring_noise*.txt"], r"src 0.7 ring seed \d+: score\s+(\d+)"),
    ("1", "standard Ronchigram fits"): ([F + "ring_noise*.txt"], r"src 1.0 ring seed \d+: score\s+(\d+)"),
    ("2", "standard Ronchigram fits"): ([F + "ring_noise*.txt"], r"src 2.0 ring seed \d+: score\s+(\d+)"),
    ("0.7", "+ joint fit"): ([F + "polish_fork.txt", T + "polish_src0.7_s*.txt"], r"src 0.7 polish seed \d+: score\s+(\d+)"),
    ("1", "+ joint fit"): ([F + "polish_fork.txt", T + "polish_src1_s*.txt"], r"src 1.0 polish seed \d+: score\s+(\d+)"),
    ("2", "+ joint fit"): ([F + "polish_fork.txt", T + "polish_src2_s*.txt"], r"src 2.0 polish seed \d+: score\s+(\d+)"),
    ("0.7", "4D-scan tuner"): ([F + "scan_0.7*.txt", T + "scan_0.7*.txt"], r"src 0.7 scan seed \d+: score\s+(\d+)"),
    ("1", "4D-scan tuner"): ([F + "scan_1*.txt", T + "scan_src1_s*.txt"], r"src 1.0 scan seed \d+: score\s+(\d+)"),
    ("2", "4D-scan tuner"): ([F + "scan_2*.txt", T + "scan_src2_s*.txt"], r"src 2.0 scan seed \d+: score\s+(\d+)"),
    ("3", "4D-scan tuner"): ([T + "scan_3*.txt"], r"src 3.0 scan seed \d+: score\s+(\d+)"),
    ("1", "scan + polish"): ([T + "scanpolish_src1_s*.txt"], r"src 1.0 scanpolish seed \d+: score\s+(\d+)"),
    ("2", "scan + polish"): ([F + "scanpolish_2_*.txt", T + "scanpolish_src2_s*.txt"], r"src 2.0 scanpolish seed \d+: score\s+(\d+)"),
    ("3", "scan + polish"): ([T + "scanpolish_src3_s*.txt"], r"src 3.0 scanpolish seed \d+: score\s+(\d+)"),
}
XS = ["point", "0.7", "1", "2", "3"]
# scan + polish is left out: the scan tuner alone already scores 100 at 0.7-3 A, so it adds nothing to show
ARMS = ["standard Ronchigram fits", "+ joint fit", "4D-scan tuner"]
COL = ["#257de0", "#f47230", "#00b894"]

data = {}
for k, (files, pat) in SRC.items():
    s = scores(files, pat)
    if s:
        data[k] = (np.mean([a for a, _ in s]), sum(b for _, b in s), len(s))
for k, v in sorted(data.items()):
    print(k, f"mean {v[0]:.1f}  aligned {v[1]}/{v[2]}")

fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=200)
w = 0.26
for j, (arm, c) in enumerate(zip(ARMS, COL)):
    for i, x in enumerate(XS):
        if (x, arm) not in data:
            continue
        m, a, n = data[(x, arm)]
        xp = i + (j - 1) * w
        ax.bar(xp, m, w * 0.92, color=c, label=arm if i == [k for k in range(len(XS)) if (XS[k], arm) in data][0] else None)
        ax.text(xp, m + 1.5, f"{a}/{n}", ha="center", va="bottom", fontsize=6.2, color="#333333")
ax.set_xticks(range(len(XS)))
ax.set_xticklabels(["point source\n(stock twin)", "0.7 A", "1 A", "2 A", "3 A"], fontsize=8)
ax.set_ylabel("mean twin score", fontsize=8.5)
ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
ax.tick_params(axis="y", labelsize=7.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
ax.set_xlabel("electron source size (Gaussian FWHM at the specimen); labels: seeds aligned", fontsize=7.5)
fig.tight_layout()
fig.savefig("packaging/fig_summary.png")
