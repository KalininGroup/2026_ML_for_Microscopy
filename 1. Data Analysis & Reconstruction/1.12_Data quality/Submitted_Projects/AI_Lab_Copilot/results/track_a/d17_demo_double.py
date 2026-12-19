"""Does the tip alarm see a double tip on track B's demo scene, and does it name the kind? Seeds 500-547, 512 lines, change at 200.

    F:/Anaconda/envs/microhack/python.exe results/track_a/d17_demo_double.py MODEL.npz [MODEL.npz ...]

Both kinds of the scene: blunting to 15 nm and the double tip of `copilot.mcp.real.double_tip`. First event of `TipTracker` only.
"""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import d2_mixed as d  # first: sets the DLL folder
from d2_mixed import np

from copilot import contracts as c
from copilot.mcp.real import double_tip, real_scene
from copilot.tracker.tracker import TipTracker


def job(key: tuple) -> tuple:
    """(line, kind) of the first event, or (-1, "")."""
    model, seed, double = key
    world = real_scene(seed=seed, **({"tip_after": double_tip(seed)} if double else {}))(0)
    tracker = TipTracker(model=model)
    tracker.reset(world.header)
    for y in range(512):
        events = tracker.step(world.step(c.Action(line=y, line_rate_hz=3.0))).events
        if events:
            return events[0].line, events[0].kind
    return -1, ""


def main() -> None:
    print("| Model | change | found after it | too early | median delay | kinds named |\n|---|---|---|---|---|---|")
    with ProcessPoolExecutor(8) as pool:
        for model in sys.argv[1:]:
            for double in (False, True):
                got = list(pool.map(job, [(model, s, double) for s in range(500, 548)]))
                late = [y - 200 for y, _ in got if y >= 200]
                print(f"| {d.Path(model).stem} | {'double tip' if double else 'blunting to 15 nm'} | {len(late)} of 48 | {sum(0 <= y < 200 for y, _ in got)} | "
                      f"{np.median(late) if late else '-'} | {dict(Counter(k for y, k in got if y >= 200))} |", flush=True)


if __name__ == "__main__":
    main()
