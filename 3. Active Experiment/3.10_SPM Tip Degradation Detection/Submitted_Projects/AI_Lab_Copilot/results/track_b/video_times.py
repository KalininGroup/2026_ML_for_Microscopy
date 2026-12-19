"""When what happens in a rendered session video, in seconds from its first frame.

    conda run -n microhack python results/track_b/video_times.py <run folder> [...] --seconds 35 --times setup_s=0 ...      (the options of the render)

alarm: the tip alarm appears on screen. hold: the scan pauses. evidence: the lines scanned again appear. decision: the agent's decision appears. goes on: the
scan runs again. shape: the reconstructed (lopsided) tip shape replaces the network's. truth: the page "check against the truth" starts.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from copilot.viewer.session import Playback  # noqa: E402


def times(folder: Path, timing: dict, fps: float = 30.0) -> dict:
    play, out = Playback(folder, **timing), {}
    shift = play.setup_s if (folder / "tuning.json").exists() else 0.0
    t = 0.0
    for m in play.moments(fps):
        view, t = play.session.views[m.scan], m.t_video + shift
        seen = {"alarm": bool(view.events), "hold": m.phase == "paused", "evidence": any(r.kind == "rescan_result" for r in view.commands), "decision": m.phase == "decided",
                "goes on": "decision" in out and m.phase == "scan", "shape": any(x.source == "blind reconstruction" for x in view.tip_maps)}
        for name, now in seen.items():
            if now and name not in out:
                out[name] = t
    end = t + 1 / fps + (play.report_s if (folder / "report.md").exists() else 0.0)
    return out | {"truth": end, "end": end + play.truth_s, "playback": play.speedup}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--times", nargs="+", default=[])
    args = ap.parse_args()
    timing = Playback.SHORT | {"seconds": args.seconds} | {k: float(v) for k, v in (x.split("=") for x in args.times)}
    for run in args.runs:
        got = times(Path(run) / "session", timing)
        assert abs(got["end"] - args.seconds) < 0.2, got
        print(f"{Path(run).name:13s}" + "  ".join(f"{k} {v:.1f}" for k, v in got.items()))
    print("all checks passed")
