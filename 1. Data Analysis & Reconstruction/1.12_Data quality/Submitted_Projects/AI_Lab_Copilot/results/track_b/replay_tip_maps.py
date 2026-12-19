"""Recompute the free-shape tip maps of a recorded session with other weights; everything else stays as recorded.

    conda run -n microhack python results/track_b/replay_tip_maps.py <run> --check                                  same weights: must reproduce the log
    conda run -n microhack python results/track_b/replay_tip_maps.py <run> <new run> --checkpoint <weights.pt>       new folder with new maps

Why this is allowed: the tip maps decide nothing. Scan, alarm, quality, holds, the agent's status and picture and its report never contain them
(`copilot/mcp/server.py` and `report.py` read no map values), so the recorded lines and decisions are those a live run would have given with
the same answers of the agent. The new run is a copy of the old folder in which only the lines of the `tip_map` records are replaced; every
other line of every log stays byte for byte the same. The maps are made as in the recording: the network sees the same (blinded) line
records in the same order, one map per line, the alarm at the first tip event. A note file in the new folder says what was done.
Text for screen and report: "tip pictures recomputed from the recorded scan with the improved network".
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import copilot.official.scoring  # noqa: E402,F401  (BLAS DLL folder on Windows)
import numpy as np  # noqa: E402

from copilot import contracts as c  # noqa: E402
from copilot.mcp.live_tip import FreeShape  # noqa: E402
from copilot.mcp.runner import blind_record  # noqa: E402


def replay(log: Path, shape: FreeShape) -> tuple[list[str], list[c.TipMap], list[c.TipMap]]:
    """(new lines of the log, old maps, new maps)."""
    out, old, new, last, alarmed, made = [], [], [], None, False, 0
    shape.reset()

    def flush():                                          # the network's step for the last line record: as in the runner, after the tracker and its event
        nonlocal last, made
        if last is not None:
            m = shape.step(blind_record(last))
            made += m is not None
            last = None
            return m
        return None

    for raw in log.read_text("utf-8").splitlines():
        r = c.loads(raw)
        if isinstance(r, c.LineRecord):
            flush()
            last = r
        elif isinstance(r, c.TipEvent) and not alarmed:
            shape.alarm(r.line)
            alarmed = True
        elif isinstance(r, c.TipMap):
            pending = flush()
            if pending is None or pending.line != r.line:
                raise RuntimeError(f"{log.name}: the network gave no map for line {r.line}; the replay does not match the recording")
            old.append(r)
            new.append(pending)
            raw = c.dumps(pending, array_dtype="<f4")
        out.append(raw)
    flush()
    if made != len(old):
        raise RuntimeError(f"{log.name}: the network gave {made} maps, the recording has {len(old)}")
    return out, old, new


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("new", nargs="?")
    ap.add_argument("--checkpoint")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--check", action="store_true", help="replay with the weights of the recording and compare")
    args = ap.parse_args()
    run = Path(args.run)
    shape = FreeShape(args.device, args.checkpoint, every=1)
    logs = sorted((run / "session").glob("scan_*.jsonl"))
    if args.check:
        for log in logs:
            lines, old, new = replay(log, shape)
            if not old:
                continue
            worst = max(float(np.abs(a.kernel - b.kernel).max()) for a, b in zip(old, new))
            same = sum(a == b for a, b in zip(log.read_text("utf-8").splitlines(), lines) if '"type":"tip_map"' not in a)
            print(f"{log.name}: {len(old)} maps recomputed, largest height difference {worst:.4f} nm; other lines unchanged: {same} of "
                  f"{len(lines) - len(old)}")
            assert worst < 0.01 and same == len(lines) - len(old)
        print("all checks passed")
        return 0
    new = Path(args.new)
    if new.exists():
        raise SystemExit(f"{new} exists")
    shutil.copytree(run, new)
    weights = Path(args.checkpoint)
    for log in sorted((new / "session").glob("scan_*.jsonl")):
        lines, old, made = replay(log, shape)
        log.write_text("\n".join(lines) + "\n", "utf-8", newline="\n")
        print(f"{log.name}: {len(made)} maps replaced")
    (new / "REPLAY.txt").write_text(
        f"Copy of {run.name}. Only the tip_map records were recomputed from the recorded lines, with the weights {weights.name} "
        f"(sha256 {hashlib.sha256(weights.read_bytes()).hexdigest()[:16]}...), on {args.device}, by results/track_b/replay_tip_maps.py. Everything else is the "
        f"recording: scan, alarm, quality, holds, the agent's decisions, words and report.\n"
        "Text for screen and report: tip pictures recomputed from the recorded scan with the improved network.\n", "utf-8")
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
