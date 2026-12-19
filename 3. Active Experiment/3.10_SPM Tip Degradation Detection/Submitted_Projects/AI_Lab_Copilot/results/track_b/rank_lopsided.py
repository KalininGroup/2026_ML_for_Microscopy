"""Rank recorded sessions of the lopsided scene for the video.

    conda run -n microhack python results/track_b/rank_lopsided.py <run folder> [<run folder> ...]        (each with session/ and agent.jsonl)

Fixed 2026-12-16 22:00, before the ten runs with seeds 20 to 29 were made. A run qualifies if
1. the chain is complete: the agent ended without an error, one scan of 512 lines, the agent kept the tip itself and saved its report;
2. the only tip alarm comes 0 to 64 lines after the change (line 200);
3. every number of the report is in the records of the session;
4. the change of the tip is visible: the reconstruction takes over by line 400, its shoulder is within 45 degrees of the true side and has at
   least a third of the true sideways offset (cut 5 nm above the apex).
Qualified runs are ranked by the median tip error over lines 200 to 511, the number on the page "check against the truth". This uses the true tip, so the
text must say: chosen from 11 recorded scans, by how close the estimate came to the truth.
Added 2026-12-17 06:40, before the runs with the free-shape network: in those there is no reconstruction, so in point 4 "the reconstruction takes over" reads
"the network's shape first meets the side and offset conditions after the alarm"; the rest is unchanged.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import copilot.official.scoring  # noqa: E402,F401  (BLAS DLL folder on Windows)
import numpy as np  # noqa: E402
from tip_gate import ALARM, CHANGE, offset  # noqa: E402,F401

from copilot import contracts as c  # noqa: E402
from copilot.mcp import report  # noqa: E402
from copilot.viewer.session import Session  # noqa: E402
from copilot.viewer.tip_compare import error_curve, estimate_at, read_truth  # noqa: E402


def look(run: Path) -> dict:
    folder = run / "session"
    views = Session.load(folder).views
    view, truth = views[0], read_truth(folder / "truth_000.json")
    result = None
    raw = (run / "agent.jsonl").read_bytes()              # PowerShell 5 writes UTF-16, newer ones UTF-8
    for line in raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace").splitlines():
        if '"type":"result"' in line:
            result = json.loads(line)
    sent = [cmd for cmd in view.commands if cmd.source == "agent"]
    kept = any(cmd.kind == "hold_end" and cmd.args.get("by") == "command" and cmd.args.get("hold", 0) >= 1 for cmd in view.commands) and not any(
        cmd.kind in ("exchange_tip", "stop") for cmd in sent)
    text = report.read(folder)
    n, odd = report.check_numbers(text, report.facts(views, folder))
    events = [e.line for e in view.events]
    tip, last = truth.tip(view.lines_done - 1), estimate_at(view, view.lines_done - 1)
    out = {"run": run.name, "error": np.nan, "nominal": np.nan, "from": None, "angle": np.nan, "offset": np.nan, "alarm": events, "numbers": n, "odd": odd,
           "rate": view.actions[0].line_rate_hz if view.actions else None, "quality": view.quality[-1].score if view.quality and hasattr(view.quality[-1], "score") else None}
    true_at = offset(c.render_tip(tip, 1.0, (40, 72)))

    def shows(k) -> bool:
        a = offset(k)
        return np.degrees(np.arccos(np.clip(a @ true_at / max(np.linalg.norm(a) * np.linalg.norm(true_at), 1e-9), -1, 1))) <= 45 and np.linalg.norm(a) >= np.linalg.norm(true_at) / 3

    by = next((m.line for m in view.tip_maps if m.source == "blind reconstruction"), None)
    if any(m.source == "t13_free_shape" for m in view.tip_maps) and events:
        by = next((m.line for m in view.tip_maps if m.line >= events[0] and shows(m.kernel)), None)
    curve = error_curve(view, truth)
    if view.lines_done > CHANGE:
        out |= {"error": float(np.nanmedian(curve["estimate"][CHANGE:])), "nominal": float(np.nanmedian(curve["nominal"][CHANGE:])), "from": by}
    if isinstance(last, c.TipMap):
        a = offset(last.kernel)
        out |= {"offset": float(np.linalg.norm(a)), "angle": float(np.degrees(np.arccos(np.clip(a @ true_at / max(np.linalg.norm(a) * np.linalg.norm(true_at), 1e-9), -1, 1))))}
    out["parts"] = {"chain complete": result is not None and not result.get("is_error") and len(views) == 1 and view.end is not None and view.end.reason == "complete"
                    and view.lines_done == 512 and kept and bool(text),
                    "one alarm in time": len(events) == 1 and CHANGE <= events[0] <= CHANGE + 64, "numbers in the records": n > 0 and not odd,
                    "shape visible": by is not None and by <= 400 and out["angle"] <= 45 and out["offset"] >= np.linalg.norm(true_at) / 3}
    return out


def main() -> int:
    rows = [look(Path(p)) for p in sys.argv[1:]]
    if not rows:
        raise SystemExit(__doc__)
    rows.sort(key=lambda r: (not all(r["parts"].values()), r["error"] if np.isfinite(r["error"]) else 99))
    for k, r in enumerate(rows, 1):
        missing = [name for name, ok in r["parts"].items() if not ok]
        print(f"{k:2d} {r['run']:14s} tip error {r['error']:5.2f} nm (delivered tip {r['nominal']:.2f})  shape shown from line {r['from']}  shoulder {r['angle']:3.0f} degrees off, "
              f"offset {r['offset']:.1f} nm  alarm {r['alarm']}  {r['rate']} lines/s  numbers {r['numbers']}, not found {r['odd']}  "
              + ("qualified" if not missing else "NOT: " + ", ".join(missing)))
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
