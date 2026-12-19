"""Comparison table + figures from logs/<variant>/ (b0..b3). Missing variants or files are skipped.

python report/make_report.py  -> report/comparison.md and report/figures/*.png
  a_tries.png      best validation mIoU so far, per try (B1-B3), B0 as reference line
  b_final.png      final result: mIoU and martensite IoU, mean ± std over the final seeds, val and test
  c_llm_cost.png   LLM cost per variant, split by step and model
  d_effort.png     effort: human minutes (time_log.csv), GPU training minutes, LLM waiting minutes
  e_test_<id>.png  per test image: SEM image, true mask, prediction of each variant (final seed 0)
Final numbers come from report/final_eval.py (final_runs.jsonl, test_results.jsonl)."""
import collections
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steelseg import logs  # noqa: E402

V = logs.VARIANTS
NAMES = {"b0": "B0 baseline", "b1": "B1 human", "b2": "B2 agent", "b3": "B3 agent"}
# validated default categorical slots (blue, orange, aqua); B0 is the reference, so neutral gray
COLOR = {"b0": "#8a8a8a", "b1": "#257de0", "b2": "#f47230", "b3": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
OUT = ROOT / "report" / "figures"


def dice(iou):
    """Dice from the pooled IoU of the frozen scorer: Dice = 2 IoU / (1 + IoU) (checked in tests/test_metrics.py)."""
    return 2 * iou / (1 + iou)


def human_minutes(v):
    p = logs.path(v, "time_log.csv")
    total = 0.0
    if p.exists():
        for row in csv.DictReader(open(p)):
            if (row.get("counts_for_comparison") or "").strip().lower() in ("1", "yes", "true"):
                try:
                    total += (datetime.fromisoformat(row["end"]) - datetime.fromisoformat(row["start"])).total_seconds() / 60
                except (KeyError, TypeError, ValueError):
                    print(f"{v}: time_log row skipped (bad start/end): {row}")
    return total


def tries(v):
    """Development tries (runs.jsonl without final runs), in order."""
    rs = [r for r in logs.read(v, "runs.jsonl") if not str(r.get("tag") or "").startswith("final")]
    return sorted([r for r in rs if r.get("try_no") is not None], key=lambda r: int(r["try_no"]))


def b0_val():
    rs = [r for r in logs.read("b0", "runs.jsonl") if r.get("val")]
    return rs[-1]["val"]["miou"] if rs else None


def stats(xs):
    a = np.array([x for x in xs if x is not None], float)
    return (a.mean(), a.std(), len(a)) if len(a) else (np.nan, np.nan, 0)


def fmt(xs, nd=3):
    m, s, n = stats(xs)
    return f"{m:.{nd}f} ± {s:.{nd}f}" if n else "-"


def collect():
    d = {}
    for v in V:
        final = [r for r in logs.read(v, "final_runs.jsonl") if r.get("status") == "ok"]
        test = [r for r in logs.read(v, "test_results.jsonl") if r.get("split", "test") == "test"]
        t = tries(v)
        best0 = b0_val()
        best, kept = best0 if best0 is not None else -1, 0
        for r in t:
            m = (r.get("val") or {}).get("miou")
            if m is not None and m > best:
                best, kept = m, kept + 1
        llm = logs.read(v, "llm_calls.jsonl")
        d[v] = dict(final=final, test=test, tries=t, kept=kept, best_try=best if t else None, llm=llm,
                    human=human_minutes(v),
                    gpu=sum(r.get("train_minutes") or 0 for r in logs.read(v, "runs.jsonl") + final),
                    llm_wait=sum(c.get("latency_s") or 0 for c in llm) / 60)
    return d


def table(d):
    lines = ["| Variant | Val mIoU | Test mIoU | Test IoU martensite | Test Dice martensite | Test frac. error MAE (pp) "
             "| Tries kept | Best try val mIoU | Human min | GPU min | LLM calls | LLM cost $ |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in V:
        x = d[v]
        if not (x["final"] or x["test"] or x["tries"] or v == "b0"):
            continue
        tm = lambda k: [r["metrics"][k] for r in x["test"]]
        kept = f"{x['kept']}/{len(x['tries'])}" if x["tries"] else "-"
        best = f"{x['best_try']:.3f}" if x["best_try"] is not None else "-"
        cost = sum(c.get("cost_usd", 0) for c in x["llm"])
        lines.append(
            f"| {NAMES[v]} | {fmt([r['val']['miou'] for r in x['final']])} | {fmt(tm('miou'))} | "
            f"{fmt(tm('iou_martensite'))} | {fmt([dice(i) for i in tm('iou_martensite')])} | {fmt(tm('frac_err_pp_mae'), 2)} | "
            f"{kept} | {best} | {x['human']:.0f} | {x['gpu']:.1f} | {len(x['llm'])} | {cost:.2f} |")
    n = max((len(d[v]["test"]) for v in V), default=0)
    note = (f"\nMean ± std over the final seeds (n = {n} per variant where complete). Val = 20 images, test = 7 images, "
            "each final model scored once on test. Tries kept = tries that beat the best so far (B0 at the start).\n")
    text = "\n".join(lines) + "\n" + note
    (ROOT / "report/comparison.md").write_text(text)
    print(text)


def style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", color=TEXT, fontsize=12)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT2)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=TEXT2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def fig_tries(d, plt):
    vs = [v for v in ["b1", "b2", "b3"] if d[v]["tries"]]
    b0 = b0_val()
    if not vs:
        print("a_tries.png skipped: no tries logged yet"); return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if b0 is not None:
        ax.axhline(b0, color=COLOR["b0"], lw=2, ls="--")
        ax.text(0.02, b0, f" B0 {b0:.3f}", color=TEXT2, va="bottom", transform=ax.get_yaxis_transform())
    for v in vs:
        t = d[v]["tries"]
        x = [int(r["try_no"]) for r in t]
        y = [(r.get("val") or {}).get("miou") for r in t]
        best, run = (b0 if b0 is not None else -1), []
        for m in y:
            best = max(best, m) if m is not None else best
            run.append(best)
        ax.plot([0] + x, [b0 if b0 is not None else run[0]] + run, color=COLOR[v], lw=2, drawstyle="steps-post", label=NAMES[v])
        ok = [(xi, yi) for xi, yi in zip(x, y) if yi is not None]
        if ok:
            ax.scatter(*zip(*ok), s=36, color=COLOR[v], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(NAMES[v], (x[-1], run[-1]), xytext=(6, 0), textcoords="offset points", color=TEXT, va="center")
    lo = ax.get_ylim()[0]
    for v in vs:  # crashed tries as x on the bottom edge
        failed = [int(r["try_no"]) for r in d[v]["tries"] if not (r.get("val") or {}).get("miou")]
        if failed:
            ax.scatter(failed, [lo] * len(failed), marker="x", color=COLOR[v], s=40, zorder=3, clip_on=False)
    style(ax, "Best validation mIoU so far, per try (dots = each try, x = crashed)", "val mIoU")
    ax.set_xlabel("try", color=TEXT2)
    fig.tight_layout(); fig.savefig(OUT / "a_tries.png", dpi=150); plt.close(fig)


def fig_final(d, plt):
    vs = [v for v in V if d[v]["final"] or d[v]["test"]]
    if not vs:
        print("b_final.png skipped: no final runs yet"); return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, title in [(axes[0], "miou", "mIoU"), (axes[1], "iou_martensite", "IoU martensite")]:
        w = 0.36
        for i, v in enumerate(vs):
            for j, (vals, lab, alpha) in enumerate([([r["val"][key] for r in d[v]["final"]], "val", 0.55),
                                                    ([r["metrics"][key] for r in d[v]["test"]], "test", 1.0)]):
                m, s, n = stats(vals)
                if not n:
                    continue
                xpos = i + (j - 0.5) * (w + 0.04)
                ax.bar(xpos, m, w, color=COLOR[v], alpha=alpha, edgecolor="white", linewidth=2)
                ax.errorbar(xpos, m, yerr=s, color=TEXT, capsize=4, lw=1.2)
                ax.text(xpos, m + s + 0.005, f"{m:.3f}", ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(vs))); ax.set_xticklabels([NAMES[v] for v in vs])
        lo = min([min([r["val"][key] for r in d[v]["final"]] + [r["metrics"][key] for r in d[v]["test"]]) for v in vs])
        ax.set_ylim(max(0, lo - 0.08), min(1, ax.get_ylim()[1] + 0.02))
        style(ax, f"{title}, mean ± std over seeds (light = val, dark = test)")
    fig.tight_layout(); fig.savefig(OUT / "b_final.png", dpi=150); plt.close(fig)


def fig_cost(d, plt):
    vs = [v for v in V if d[v]["llm"]]
    if not vs:
        print("c_llm_cost.png skipped: no LLM calls logged"); return
    steps = ["summary", "search_queries", "plan", "write_code"]
    steps += sorted({c["purpose"] for v in vs for c in d[v]["llm"]} - set(steps))
    shades = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bottom = np.zeros(len(vs))
    for k, s in enumerate(steps):
        vals, models = [], []
        for v in vs:
            cs = [c for c in d[v]["llm"] if c["purpose"] == s]
            vals.append(sum(c.get("cost_usd", 0) for c in cs))
            models.append("/".join(sorted({c["model"].replace("claude-", "") for c in cs})))
        vals = np.array(vals)
        if not vals.any():
            continue
        ax.bar(range(len(vs)), vals, 0.55, bottom=bottom, color=shades[k % len(shades)], edgecolor="white", linewidth=2, label=s)
        for i, (val, m) in enumerate(zip(vals, models)):
            if val > 0.06 * max(bottom.max() + vals.max(), 1e-9):
                ax.text(i, bottom[i] + val / 2, f"{m}  {val:.2f} $", ha="center", va="center", color="white", fontsize=8)
        bottom += vals
    for i, tot in enumerate(bottom):
        ax.text(i, tot, f"{tot:.2f} $", ha="center", va="bottom", color=TEXT)
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.set_xticks(range(len(vs))); ax.set_xticklabels([NAMES[v] for v in vs])
    style(ax, "LLM cost per variant, by step (label = model)", "US $")
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "c_llm_cost.png", dpi=150); plt.close(fig)


def fig_effort(d, plt):
    vs = [v for v in V if d[v]["human"] or d[v]["gpu"] or d[v]["llm_wait"]]
    if not vs:
        print("d_effort.png skipped: no effort data"); return
    kinds = [("human", "human work (time_log)"), ("gpu", "GPU training"), ("llm_wait", "waiting for LLM")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (k, title) in zip(axes, kinds):
        vals = [d[v][k] for v in vs]
        ax.bar(range(len(vs)), vals, 0.55, color=[COLOR[v] for v in vs], edgecolor="white", linewidth=2)
        for i, val in enumerate(vals):
            ax.text(i, val, f"{val:.0f}", ha="center", va="bottom", color=TEXT)
        ax.set_xticks(range(len(vs))); ax.set_xticklabels([NAMES[v].split()[0] for v in vs])
        style(ax, title, "minutes" if k == "human" else None)
    fig.tight_layout(); fig.savefig(OUT / "d_effort.png", dpi=150); plt.close(fig)


def fig_examples(d, plt):
    from PIL import Image
    from steelseg.data import load_pair
    from matplotlib.colors import ListedColormap
    runs = {}
    for v in V:  # seed 0 of the final runs (else the first one tested)
        t = sorted(d[v]["test"], key=lambda r: (r.get("seed") != 0, r.get("seed")))
        if t and (ROOT / "outputs" / t[0]["run_id"] / "test_preds").exists():
            runs[v] = t[0]["run_id"]
    if not runs:
        print("e_test_*.png skipped: no test predictions in outputs/ (unpack the final zip there)"); return
    ids = d[next(iter(runs))]["test"][0]["metrics"]["image_ids"]
    cmap = ListedColormap(["#d9d9d9", "#1757ac", "#ffffff"])  # ferrite light gray, martensite dark blue, ignore white
    for i in ids:
        try:
            img, gt = load_pair(i)
        except FileNotFoundError:
            print("e_test_*.png skipped: run scripts/prepare_data.py first (needs data/processed/test)"); return
        panels = [("SEM image", img, "gray"), ("True mask", np.where(gt == 255, 2, gt), cmap)]
        for v, rid in runs.items():
            p = np.array(Image.open(ROOT / "outputs" / rid / "test_preds" / f"{i}.png"))
            acc = (p == gt)[gt != 255].mean() * 100
            panels.append((f"{NAMES[v]} ({acc:.1f}% px)", np.where(gt == 255, 2, p), cmap))
        fig, ax = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.6))
        for a, (t, im, cm) in zip(ax, panels):
            a.imshow(im, cmap=cm, vmin=0, vmax=1 if cm == "gray" else 2, interpolation="nearest")
            a.set_title(t, fontsize=10, color=TEXT); a.axis("off")
        fig.suptitle(f"Test image {i}: light gray = ferrite, dark blue = martensite, white = ignored", fontsize=10, color=TEXT2)
        fig.tight_layout(); fig.savefig(OUT / f"e_{i}.png", dpi=120); plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    d = collect()
    table(d)
    for f in [fig_tries, fig_final, fig_cost, fig_effort, fig_examples]:
        try:
            f(d, plt)
        except Exception as e:  # one broken figure must not stop the others
            print(f"{f.__name__} failed: {e!r}")


if __name__ == "__main__":
    main()
