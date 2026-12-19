r"""工場の全試行の点数を、タスクごとに並べて描く。入力は results/factory/log.csv、出力は results/figs/05_progress.png。

  .\.venv\Scripts\python.exe scripts\05_plot_progress.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factory.paths import FIGS, RESULTS  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
BLUE, GRAY, INK, SUB = "#257de0", "#b9b9b9", "#191919", "#666666"
TASKS = [("tem_autofocus", ""), ("eucentric_height", ""), ("raster_count", ""),
         ("center_c2_aperture", "試行3・5〜7は較正値入りの版"), ("find_particles", "採点の座標のずれで合格できない")]

with open(RESULTS / "factory" / "log.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 5, figsize=(15, 3.9), sharey=True, facecolor="white")
for ax, (task, memo) in zip(axes, TASKS):
    r = [x for x in rows if x["task"] == task and "の後]" not in x["note"]]   # 続けて動かす条件は別物なので除く
    r.sort(key=lambda x: int(x["attempt"]))
    best = RESULTS / "factory" / task / "best.json"
    b = json.loads(best.read_text(encoding="utf-8")) if best.exists() else {}
    adopted = b.get("attempt")
    for kind, face in (("試行", "white"), ("検証", BLUE)):
        p = [x for x in r if x["kind"] == kind]
        ax.scatter([int(x["attempt"]) for x in p], [float(x["score"]) for x in p], s=46, zorder=3, clip_on=False,
                   facecolor=face, edgecolor=BLUE, linewidth=1.6, label={"試行": "開発用の seed", "検証": "検証用の12 seed"}[kind])
    for x in r:
        if int(x["attempt"]) == adopted:
            ax.annotate(f"最終版 {b['score']:.3f}", (adopted, float(x["score"])), xytext=(0, -24), ha="center",
                        textcoords="offset points", color=INK, fontsize=10)
            ax.scatter([adopted], [float(x["score"])], s=150, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=4, clip_on=False)
    ax.set_title(task, loc="left", fontsize=11.5, color=INK, pad=14)
    if memo:
        ax.text(0.03, 0.5, memo, transform=ax.transAxes, fontsize=9, color=SUB)
    n = max(int(x["attempt"]) for x in r)
    ax.set_xlim(0.2, max(n, 6) + 0.8)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
    ax.set_xlabel("試行の番号", color=SUB, fontsize=9.5)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SUB, length=0, labelsize=9)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
axes[0].set_ylabel("点数 = 成功率 ÷ (1 + 平均秒数/300)", color=SUB, fontsize=9.5)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.995, 1.0))
fig.text(0.012, 0.95, "スキル工場の点数の推移", fontsize=14, color=INK)
fig.text(0.012, 0.012, "秒数は PC の負荷で変わるので、0.05 程度の差には計算機の混み具合も含まれる。", fontsize=9, color=SUB)
fig.tight_layout(rect=(0, 0.04, 1, 0.92))
FIGS.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGS / "05_progress.png", dpi=150)
print(FIGS / "05_progress.png")
