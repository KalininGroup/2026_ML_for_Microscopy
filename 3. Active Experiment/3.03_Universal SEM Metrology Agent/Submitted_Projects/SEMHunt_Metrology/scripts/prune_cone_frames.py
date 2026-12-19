"""Keep the disk from filling during long cone collections: the frame images of finished cone practice runs are
deleted once the run's pillar profile is in the calibration cache (runs/cache/cone_cal), which is all the
calibration reads of a run's frames (cone_calibrate.profile). The trace, run.json and the frames' JSON sidecars stay.

    python scripts/prune_cone_frames.py --since 20261216-045500 [--loop 120] [--dry] [--others]

Only folders named at or after --since are touched, only once they are five minutes old, and never a run without
pillar frames (a failed run is kept whole for diagnosis). A cone run is about 18 MB of 16-bit PNG; three sessions
collecting write 5 GB an hour."""
import argparse, glob, os, sys, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cone_calibrate as cc


def prune(since: str, dry: bool) -> tuple[int, float]:
    n, mb = 0, 0.0
    now = time.time()
    for d in sorted(glob.glob(str(cc.RUNS / "*-practice-cone-angle"))):
        name = os.path.basename(d)
        if name[:15] < since or now - os.path.getmtime(d) < 300 or not os.path.exists(d + "/run.json"):
            continue
        pngs = glob.glob(d + "/frames/*.png")
        if not pngs:
            continue
        try:
            pr = cc.profile(Path(d))                    # reads the frames once and stores the profile
        except Exception:
            continue
        if pr is None:
            continue
        size = sum(os.path.getsize(p) for p in pngs) / 1e6
        if not dry:
            for p in pngs:
                os.remove(p)
            Path(d, "frames", "PRUNED.txt").write_text(
                "Frame images removed by scripts/prune_cone_frames.py after the pillar profile was cached "
                "(runs/cache/cone_cal). The JSON sidecars and the trace are complete.\n")
        n, mb = n + 1, mb + size
    return n, mb


def prune_correct(since: str, dry: bool) -> tuple[int, float]:
    """The other tasks (``--others``): frame images of practice runs that were judged correct. A run that failed
    for any reason is kept whole."""
    import json
    n, mb = 0, 0.0
    now = time.time()
    for d in sorted(glob.glob(str(cc.RUNS / "*-practice-*"))):
        name = os.path.basename(d)
        if name.endswith("cone-angle") or name[:15] < since or now - os.path.getmtime(d) < 300:
            continue
        pngs = glob.glob(d + "/frames/*.png")
        if not pngs:
            continue
        try:
            ok = bool((json.load(open(d + "/run.json")).get("verdict") or {}).get("correct"))
        except Exception:
            continue
        if not ok:
            continue
        size = sum(os.path.getsize(p) for p in pngs) / 1e6
        if not dry:
            for p in pngs:
                os.remove(p)
            Path(d, "frames", "PRUNED.txt").write_text(
                "Frame images removed by scripts/prune_cone_frames.py --others (the run was judged correct). "
                "The JSON sidecars and the trace are complete.\n")
        n, mb = n + 1, mb + size
    return n, mb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", required=True, help="first run folder to touch, as YYYYMMDD-HHMMSS")
    ap.add_argument("--loop", type=float, default=0.0, help="repeat every this many seconds")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--others", action="store_true", help="also the frame images of correct runs of the other tasks")
    a = ap.parse_args()
    while True:
        n, mb = prune(a.since, a.dry)
        if a.others:
            n2, mb2 = prune_correct(a.since, a.dry)
            n, mb = n + n2, mb + mb2
        if n:
            print(time.strftime("%H:%M:%S"), f"{n} runs, {mb:.0f} MB of frame images {'would be ' if a.dry else ''}removed", flush=True)
        if not a.loop:
            break
        time.sleep(a.loop)
