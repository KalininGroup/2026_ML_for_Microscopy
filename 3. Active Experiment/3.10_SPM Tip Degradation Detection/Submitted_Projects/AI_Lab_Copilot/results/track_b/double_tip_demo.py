"""The second-tip check inside the whole demo chain (tracker, speed planner, quality, live tip maps), no agent.

    conda run -n microhack python results/track_b/double_tip_demo.py 400 424 model_v3.npz > results/track_b/double_tip_demo_400_423.txt

Three scans per seed on the demo surface, change at line 200 of 512: second apex (`real.double_tip`), blunt tip (15 nm), no change.
Image error after the change: `tip_compare.image_error_nm`, lines 200-511, nm, by the viewer's rule (`TipRemover`): as recorded,
fresh tip removed from all lines, network maps removed (as before the check existed), tip of the second-tip check removed
from its first doubled line on (what the viewer shows), true tip removed. Tip error: `tip_error_nm` at the last line.
Grade: track Q's tip grade at the end, with the estimated and with the true tip. Third argument: model file of track A's tip alarm.
Simulation only. Medians [quartiles]. Seeds 400-423 are the final test seeds of the check; nothing was tuned on them here.
"""
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from copilot import contracts as c
KINDS, CHANGE, N = ("double", "blunt", "none"), 200, 512


def job(a):
    kind, seed, model = a
    import torch; torch.set_num_threads(2)
    from copilot.learned.tip_map import LiveTipMap
    from copilot.mcp.real import N_REFERENCES, _REFERENCE, double_tip, real_parts, real_scene, spike_surface
    from copilot.mcp.runner import run_session
    from copilot.quality.score import tip_part
    from copilot.viewer.replay import _levelled
    from copilot.viewer.scan_view import SECOND_TIP, ScanView, second_tip_event
    from copilot.viewer.tip_compare import TipRemover, image_error_nm, tip_error_nm
    make = real_scene(seed=seed, tip_after=double_tip(seed) if kind == "double" else None)
    i = 1 if kind == "none" else 0
    tips, s = make.truth(i)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        run_session(tmp, lambda _: make(i), *real_parts(model), blind=True, hold_s=0.0, speedup=None, tip_maps=LiveTipMap(),
                    goal={"text": "bench", "min_quality": 0.75})
        v = ScanView.from_log(Path(tmp) / "scan_000.jsonl")
    ev = second_tip_event(v)
    error = lambda z: image_error_nm(z, s, CHANGE, N)

    def other(tip_of_line=None, events=(), maps=()):
        w = ScanView(); w.update([v.header]); w.height_trace[:] = v.height_trace; w.lines_done = N
        w.tips, w.events, w.tip_maps = tip_of_line, list(events), list(maps)
        return error(TipRemover().update(w))
    depth = float(np.ptp(np.percentile(s, [0.1, 99.9])))
    refs = [spike_surface((256, 256), 1.0, k, _REFERENCE) for k in range(1, N_REFERENCES + 1)]
    grade = v.quality[-1].tip
    first = next((q.line for q in v.quality if ev and q.line >= ev.line and q.parts["combined"] is not None), None)
    return {"kind": kind, "seed": seed, "found": None if ev is None else ev.line, "onset": None if ev is None else ev.onset_line,
            "others": [e.line for e in v.events if e.source != SECOND_TIP], "graded": first,
            "alarm": next((q.line for q in v.quality if q.alarm), None),
            "image": (error(_levelled(v.height_trace)), other([c.NOMINAL_TIP] * N), other(maps=v.tip_maps),
                      error(TipRemover().update(v)), other(tips, [c.TipEvent(line=CHANGE)] if i == 0 else [])),
            "tip": None if ev is None else (tip_error_nm(v.tips[-1], tips[-1], 1.0, depth), tip_error_nm(c.NOMINAL_TIP, tips[-1], 1.0, depth)),
            "grade": (grade, tip_part(tips[-1], refs, 1.0, c.NOMINAL_TIP)["tip"])}


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]), int(sys.argv[2]))
    with ProcessPoolExecutor(6) as p: rows = list(p.map(job, [(k, s, sys.argv[3]) for k in KINDS for s in seeds]))
    q = lambda x: "{1:.2f} [{0:.2f}, {2:.2f}]".format(*np.percentile(x, [25, 50, 75])) if len(x) else "-"
    m = lambda x: f"{np.median(x):g} ({min(x)} to {max(x)})" if len(x) else "-"
    print(f"tip alarm: {sys.argv[3]}")
    for k in KINDS:
        z = [r for r in rows if r["kind"] == k]; hit = [r for r in z if r["found"] is not None]
        print(f"\n{k}, {len(z)} scans: second tip reported in {len(hit)}, before line {CHANGE} in {sum(r['found'] < CHANGE for r in hit)}; tip alarm of track A "
              f"in {sum(any(e >= CHANGE for e in r['others']) for r in z)}, false in {sum(any(e < CHANGE or k == 'none' for e in r['others']) for r in z)}")
        im = np.array([r["image"] for r in z])
        for j, name in enumerate(("as recorded", "fresh tip removed", "network maps removed", "as the viewer shows it", "true tip removed")):
            print(f"  image error, {name}: {q(im[:, j])}" + (f", better than the fresh tip in {int((im[:, j] < im[:, 1]).sum())}" if j > 1 else ""))
        if hit:
            t = np.array([r["tip"] for r in hit])
            print(f"  reported at line {m([r['found'] for r in hit])}, dated back to {m([r['onset'] for r in hit])}; tip error {q(t[:, 0])}, fresh tip {q(t[:, 1])}")
            print(f"  first quality number after it at line {m([r['graded'] for r in hit if r['graded']])} in {sum(r['graded'] is not None for r in hit)}")
        g = np.array([r["grade"] for r in z if r["grade"][0] is not None])
        if len(g): print(f"  tip grade at the end in {len(g)}: {q(g[:, 0])}, with the true tip {q(g[:, 1])}, largest difference {np.abs(g[:, 0] - g[:, 1]).max():.2f}")
        print(f"  quality alarm in {sum(r['alarm'] is not None for r in z)}")
        if "-v" in sys.argv: print(*z, sep="\n")
