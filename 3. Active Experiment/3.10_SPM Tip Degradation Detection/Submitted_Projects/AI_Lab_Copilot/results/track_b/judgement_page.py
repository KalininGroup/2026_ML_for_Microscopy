"""Still "the same damage, another goal, another decision" from the runs of `judgement.py`.

    conda run -n microhack python results/track_b/judgement_page.py RUNS_FOLDER SEED OUT.png PREFIX [PREFIX ...]

The words are those of the runs with the scene SEED (first prefix that has it), the counts are over all runs given."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib

matplotlib.use("Agg")
from copilot.viewer.replay import _levelled
from copilot.viewer.scan_view import ScanView
from copilot.viewer.session_figure import _ALERT, _GOOD, _INK, _INK2, _LUT, H, W, SessionFigure, _px
from copilot.viewer.session_pages import _quote, _style
import numpy as np

GOALS = {"widths": "measure the widths", "heights": "only the heights", "count": "only count the features"}
TIPS = {"blunt": "The tip has become blunt", "double": "The tip has become double"}


def decision(path):
    v = ScanView.from_log(path / "session" / "scan_000.jsonl")
    d = [r for r in v.commands if r.kind in ("continue", "exchange_tip", "stop") and r.source == "agent" and r.line > 200]
    return (v, d[-1]) if d else (v, None)


def main(folder, seed, out, *prefixes):
    folder = Path(folder)
    with matplotlib.rc_context(_style()):
        pic = SessionFigure()
        pic.fig.set_facecolor("white")
        pic._text("title", 40, 50, "The same damage, another goal, another decision", 29, weight="bold")
        pic._chip("simulated", W - 40, 50, "SIMULATED SCAN", fill=("white", _INK), ink=_INK)
        pic._rule(40, W - 40, 92)
        xs = [560, 1010, 1460]
        for x, (g, text) in zip(xs, GOALS.items()):
            pic._text("", x, 124, "Goal", 14.5, colour=_INK2)
            pic._text(f"goal_{g}", x, 154, text, 20, weight="semibold")
        for j, (tip, title) in enumerate(TIPS.items()):
            y = 200 + 420 * j
            pic._rule(40, W - 40, y)
            view, _ = decision(next(folder / f"{p}_{tip}_heights_{seed}" for p in prefixes if (folder / f"{p}_{tip}_heights_{seed}").exists()))
            z = _levelled(view.height_trace)
            lo, hi = np.percentile(z[np.isfinite(z)], [0.5, 99.8])
            part = z[120:280, :256]
            ax = pic.fig.add_axes(_px(40, y + 64, 470, 470 * part.shape[0] / part.shape[1]))
            ax.imshow(_LUT[np.clip((part - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)], interpolation="auto", aspect="auto")
            ax.axhline(80, color=_ALERT, lw=2.4)
            ax.set(xticks=[], yticks=[])
            pic._text("", 40, y + 34, title, 20, weight="semibold")
            pic._text("", 40, y + 382, "red line: the tip changes (line 200)", 14.5, colour=_INK2)
            for x, g in zip(xs, GOALS):
                runs = [p for q in prefixes for p in sorted(folder.glob(f"{q}_{tip}_{g}_*"))]
                got = {p: decision(p)[1] for p in runs}
                kinds = [d.kind for d in got.values() if d is not None]
                shown = next(d for p, d in got.items() if d is not None and p.name.endswith(f"_{seed}"))
                exchange = shown.kind == "exchange_tip"
                pic._text(f"{tip}_{g}", x, y + 38, "Exchange the tip" if exchange else "Keep the tip, go on", 22, weight="semibold", colour=_ALERT if exchange else _GOOD)
                pic._text("", x, y + 72, f"same decision in {kinds.count(shown.kind)} of {len(kinds)} runs", 14.5, colour=_INK2)
                _quote(pic, f"{tip}_{g}_words", x, y + 98, 410, shown.args.get("reason", ""), 8, size=15)
        pic._text("", 40, 1048, f"Claude Code as the agent, {len(list(prefixes)) * 3} different simulated scenes per field; the agent sees the recorded lines and the estimates, never the truth.", 14, colour=_INK2)
        pic.fig.savefig(out, dpi=100)


if __name__ == "__main__":
    main(*sys.argv[1:])
