"""Shared end-to-end test of the interfaces in `copilot.contracts` (work package P0.1).

    conda run -n microhack python -m copilot.e2e          (from the repo root; prints "all checks passed")

A small simulated scan with a double tip from the middle on goes line by line through the world
(`sim.world.SimWorld`), a dummy estimator, the log writer, and back through the follower and the viewer's
`ScanView`. Needs numpy and numba only; the comparison with Auburn's tip kernel runs when the emulator is
found (env AUBURN_ROOT) and is skipped otherwise. Every work package runs this next to its own self-check.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from copilot import contracts as c
from copilot.log import LogFollower, LogWriter, read_log
from copilot.samples.scan import sample_world, scan_sample
from copilot.sim.afm_sim import NOISE_OFF
from copilot.viewer.scan_view import ScanView


class DummyEstimator:
    """Stand-in for a tip tracker: knows nothing, reports the nominal tip, and raises one made-up event at
    `event_line`. Shows the shape of an estimator; it reads only what an official detector may read."""

    def __init__(self, event_line: int, tip_after: c.TipParams):
        self.event_line, self.tip_after = event_line, tip_after

    def reset(self, header: c.ScanHeader) -> None:
        self.tip = header.nominal_tip
        self.segment = 0
        self.rows = []

    def step(self, rec: c.LineRecord) -> c.TrackerRecord:
        self.rows.append(0.5 * (rec.height_trace + rec.height_retrace))
        events = ()
        if rec.line == self.event_line:
            events = (c.TipEvent(line=rec.line, onset_line=rec.line - 1, kind="double_tip", confidence=0.9,
                                 tip_before=self.tip, tip_after=self.tip_after, source="dummy"),)
            self.tip, self.segment = self.tip_after, 1
        p = 1.0 if self.segment else 0.0
        probs = (0.0, 0.0, 0.0, 1.0, 0.0) if self.segment else (1.0, 0.0, 0.0, 0.0, 0.0)
        flat = float(np.ptp(rec.height_trace)) < 1e-3
        return c.TrackerRecord(line=rec.line, p_event=p, class_probs=probs, tip=self.tip, tip_confidence=0.5,
                               stripe_state="flat" if flat else "informative", segment=self.segment, events=events)

    def finalize(self) -> dict:
        surface = np.stack(self.rows)
        return {"tip_radius_per_line": np.full(surface.shape[0], self.tip.effective_radius_nm), "surface": surface}


def _surface(ny: int, nx: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(5)))
    s = rng.normal(0.0, 0.1, (ny, nx))
    s[rng.integers(2, ny - 2, 12), rng.integers(8, nx - 8, 12)] += 12.0       # sharp spikes show the tip
    return s


def main() -> int:
    t_all = time.perf_counter()
    fails: list[str] = []

    def report(tag: str, ok: bool, text: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    # (a) tip description and tip-to-shape function ----------------------------------------------------------
    double = c.TipParams(lobes=(c.Lobe(6.0, -4.0, 1.0, 2.0, kind="apex"),))
    debris = c.TipParams(radius_nm=13.0, lobes=(c.Lobe(26, 2, 1, 48, 20, 6), c.Lobe(-3, 16, 0.2, 8, 6, 8)))
    k = c.render_tip(double, 1.0, 10)
    kd = c.render_tip(debris, 1.0, (20, 40))
    ok = (k.shape == (21, 21) and k[10, 10] == 0 and k.max() == 0 and abs(k[10 - 4, 10 + 6] + 1.0) < 1e-12
          and kd.shape == (41, 81) and kd[20 + 2, 40 + 26] == -1.0 and (kd <= 0).all()
          and c.loads(c.dumps(debris)) == debris and hash(c.loads(c.dumps(double))) == hash(double)
          and c.tip_half_width_px(c.NOMINAL_TIP, 1.0, 12.0) >= 4)
    report("a", ok, "render_tip: apex 0 at the centre, kernel <= 0, lobe (du, dv, recess) lands at column +du, row "
                    "+dv, value -recess; tips survive the JSON round trip unchanged")

    root = os.environ.get("AUBURN_ROOT")
    code = Path(root) / "code" if root else None
    if code is not None and code.is_dir():
        sys.path.insert(0, str(code))
        from simulator import tips as auburn_tips
        n = 0
        same = True
        for kind in auburn_tips.CLASSES:
            for seed in range(4):
                for px in (1.0, 5.0):
                    sched, _ = auburn_tips.sample_tip_schedule(kind, seed=seed, pixel_size_nm=px, n_lines=1024)
                    for state in {sched[0], sched[len(sched) // 2], sched[-1]}:
                        h = min(auburn_tips.half_width_px([state], px, 30.0), 70)
                        ours = c.TipParams.from_auburn(state)
                        same &= np.array_equal(c.render_tip(ours, px, h, dtype=np.float32),
                                               auburn_tips.tip_kernel(state, px, h))
                        same &= c.tip_half_width_px(ours, px, 30.0) == auburn_tips.half_width_px([state], px, 30.0)
                        n += 1
        report("a2", same and tuple(auburn_tips.CLASSES) == c.CLASSES,
               f"{n} Auburn tip states (5 classes, 1 and 5 nm/px): render_tip(from_auburn(state)) as float32 is "
               f"bit-identical to Auburn tip_kernel, same half-width, same class order")
    else:
        print("SKIP (a2) Auburn emulator not found (set AUBURN_ROOT): kernel comparison skipped", flush=True)

    # (b) world -> estimator -> log, followed while it grows -------------------------------------------------
    ny, nx, px, change = 16, 96, 1.0, 8
    surface = _surface(ny, nx)
    tips = [c.NOMINAL_TIP] * change + [double] * (ny - change)
    world = sample_world(surface, tips, pixel_size_nm=px, line_rate_hz=4.0, scan_seed=3, scan_id="e2e",
                         meta={"sample": "spikes", "type": "free text survives"})
    est = DummyEstimator(event_line=change + 2, tip_after=double)
    est.reset(world.header)
    ok_types = isinstance(world, c.World) and isinstance(est, c.Estimator)
    tmp = Path(tempfile.mkdtemp(prefix="copilot_e2e_"))
    path = tmp / "scan.jsonl"
    follower, live = LogFollower(path), ScanView()
    recs, tracks = [], []
    seen_partial = True
    with LogWriter(path, world.header) as log:
        while True:
            y = world.line
            speed = np.ones(nx)
            speed[nx // 3: nx // 2] = 0.5                 # slower over one stretch, same line time
            action = c.Action(line=y, speed=speed, gains={"Ki": 4000.0 + 100.0 * y}) if y < ny else None
            rec = world.step(action)
            if rec is None:
                break
            official = c.LineRecord.official(rec.line, rec.height_trace, rec.height_retrace, px)
            tr = est.step(official)                       # the estimator sees only the official fields
            for r in (action, rec, tr, *tr.events):
                log.write(r)
            log.write(c.QualityRecord(line=y, general=0.8, tip=1.0 if tr.segment == 0 else 0.6, goal=0.7,
                                      alarm=tr.segment == 1, parts={"noise_pm": 35.0}))
            if tr.events:
                log.write(c.Message("tip event: double tip", level="warning", line=y, source="dummy"))
                log.write(c.Command("set_goal", {"goal": "overview"}, line=y, source="e2e"))
                log.write(c.TipMap(line=y, first_line=y - 9, pixel_size_nm=px, kernel=c.render_tip(double, px, (10, 14)),
                                   valid_depth_nm=20.0, class_probs=(0, 0, 0, 1, 0), error_nm=0.5, source="dummy"))
            recs.append(rec)
            tracks.append(tr)
            live.update(follower.poll())
            seen_partial &= live.lines_done == y + 1 and live.end is None
        log.end(c.ScanEnd(lines_done=ny))
    live.update(follower.poll())
    with open(path, "ab") as f:                           # an unfinished last line must be ignored
        f.write(b'{"type":"message","text":"cut off he')
    view = ScanView.from_log(path)
    raw = path.read_text(encoding="utf-8").splitlines()
    strict = all(json.loads(line, parse_constant=lambda s: 1 / 0) is not None for line in raw[:-1])

    ht = np.stack([r.height_trace for r in recs])
    er = np.stack([r.error_retrace for r in recs])
    vh, wh = view.header, world.header
    parts = {
        "protocols": ok_types, "follower saw each line as it was written": seen_partial, "strict JSON": strict,
        "header": (vh.scan_id, vh.n_lines, vh.n_px, vh.pixel_size_nm, vh.line_rate_hz, vh.source, vh.scan_seed,
                   vh.nominal_tip, vh.contract_version) == ("e2e", ny, nx, px, 4.0, "afm_sim", 3, c.NOMINAL_TIP,
                                                            c.CONTRACT_VERSION) and vh == c.loads(c.dumps(wh)),
        "header meta": (vh.meta["type"] == "free text survives" and vh.meta["loop"]["z_max_nm"] is None
                        and vh.meta["loop"]["Ki"] == wh.meta["loop"]["Ki"]),
        "end": view.lines_done == ny and view.end == c.ScanEnd(ny) and live.end == view.end,
        "record count": len(read_log(path)) == len(raw) - 1,
        "height": np.array_equal(view.height_trace, ht.astype(np.float32)),
        "error": np.array_equal(view.error_retrace, er.astype(np.float32)),
        "live == replay": np.array_equal(live.height_retrace, view.height_retrace),
        "timing": np.allclose(view.t_start_s, [r.t_start_s for r in recs]),
        "actions": (len(view.actions) == ny and np.array_equal(view.actions[5].speed, speed)
                    and view.actions[5].gains == {"Ki": 4500.0} and recs[5].diag["setpoint_nm"] == 5.0),
    }
    ok = all(parts.values())
    if not ok:
        print("     failed parts:", ", ".join(name for name, good in parts.items() if not good))
    report("b", ok, f"{ny} simulated lines ({nx} px) -> dummy estimator -> log ({path.stat().st_size / 1e3:.0f} kB, "
                    f"{len(raw) - 1} records, strict JSON) -> follower while the scan ran and ScanView afterwards: "
                    f"header, both height and error images (float32), timing, actions identical; cut-off last "
                    f"line ignored")

    # (c) events, tracker, quality, messages -------------------------------------------------------------------
    ev = view.events
    ok = (len(ev) == 1 and ev[0] == tracks[change + 2].events[0] and ev[0].tip_after == double
          and ev[0].tip_before == c.NOMINAL_TIP and view.tip == double and view.tips[0] == c.NOMINAL_TIP
          and np.array_equal(view.p_event, [t.p_event for t in tracks])
          and np.array_equal(view.class_probs[-1], (0, 0, 0, 1, 0)) and view.stripe_state[3] in c.STRIPE_STATES
          and np.array_equal(c.render_tip(view.tip, px, 10), k)
          and int(np.nansum(view.quality_tip < 0.7)) == ny - change - 2 and view.quality[-1].alarm
          and view.messages[0].level == "warning" and view.commands[0].args == {"goal": "overview"})
    from copilot.tip.villarrubia import dilate, erode
    tm = view.tip_maps[0]
    kern = c.render_tip(double, px, (10, 14))
    lobe = double.lobes[0]
    flat = np.zeros((41, 61))
    flat[20, 30] = 15.0
    low = tm.eroding_kernel()
    ok &= (len(view.tip_maps) == 1 and not view.unknown and np.array_equal(tm.kernel, kern.astype(np.float32))
           and (tm.line, tm.first_line, tm.class_probs, tm.error_nm) == (change + 2, change - 7, (0, 0, 0, 1, 0), 0.5)
           and tm.kernel[10 + round(lobe.dv_nm), 14 + round(lobe.du_nm)] > -lobe.recess_nm - 0.5
           and np.array_equal(low == -1000.0, kern < -20.0)
           and np.abs(erode(dilate(flat, kern), low) - flat)[20, 30] < 0.01)
    bad_kernel = kern.copy()
    bad_kernel[0, 0] = -np.inf
    for bad in (dict(kernel=bad_kernel), dict(kernel=kern[:-1]), dict(kernel=kern - 1), dict(first_line=99)):
        try:
            c.TipMap(**{**dict(line=9, first_line=0, pixel_size_nm=px, kernel=kern, valid_depth_nm=20.0), **bad})
            ok = False
        except ValueError:
            pass
    report("c", ok, f"event at line {ev[0].line if ev else None} (onset {ev[0].onset_line if ev else None}) with "
                    f"tip before and after, p_event curve, class probabilities, quality with alarm, message and "
                    f"command read back equal; the logged tip renders to the same kernel; "
                    f"the tip map reads back equal, with its second apex in place, and bad maps are refused")

    # (d) the world is the simulator, and it is repeatable ------------------------------------------------------
    whole = scan_sample(surface, tips, pixel_size_nm=px, line_rate_hz=4.0, scan_seed=3, speed=speed,
                        gains=[{"Ki": 4000.0 + 100.0 * y} for y in range(ny)])
    again = sample_world(surface, tips, pixel_size_nm=px, line_rate_hz=4.0, scan_seed=3)
    rec0 = again.step(c.Action(0, speed=speed, gains={"Ki": 4000.0}))
    quiet = scan_sample(surface, tips, pixel_size_nm=px, line_rate_hz=0.5, noise=NOISE_OFF)
    ghost = world.truth["ideal"][change:] - scan_sample(surface, c.NOMINAL_TIP, pixel_size_nm=px, noise=NOISE_OFF)[
        "ideal"][change:]
    rmse = float(np.sqrt(np.mean((quiet["height_trace"] - quiet["ideal"]) ** 2)))
    fin = est.finalize()
    ok = (np.array_equal(whole["height_trace"], ht) and np.array_equal(whole["error_retrace"], er)
          and np.array_equal(rec0.height_trace, recs[0].height_trace) and rmse < 0.3
          and np.array_equal(world.truth["ideal"][:change - 4], quiet["ideal"][:change - 4]) and ghost.max() > 5.0
          and fin["surface"].shape == (ny, nx) and (fin["tip_radius_per_line"] > 0).all())
    try:
        again.step(c.Action(5))
        ok = False
    except ValueError:
        pass
    for bad in (dict(p_event=float("nan")), dict(p_event=0.2, class_probs=(0.5, 0.2, 0.2, 0.2, 0.2))):
        try:
            c.TrackerRecord(line=0, **bad)
            ok = False
        except ValueError:
            pass
    off = c.ScanHeader.official({"scan_id": "v1", "pixel_size_nm": 5.0, "fov_nm": 5120.0, "nominal_R0_nm": 2.0,
                                 "nominal_alpha_deg": 15.0, "n_lines": 1024, "n_columns": 1024,
                                 "scan_angle_deg": 0, "sample_category": "beads", "sample_source": "analytic"})
    row = np.arange(4, dtype=np.float32)
    row.setflags(write=False)
    ok &= (off.n_px == 1024 and off.nominal_tip == c.NOMINAL_TIP and "sample_category" not in off.meta
           and off.source == "auburn_official" and c.LineRecord.official(0, row, row, 5.0).height_trace is row)
    report("d", ok, f"line-by-line world == afm_sim.scan_image with the same actions (bit-identical); same seed "
                    f"repeats; the double tip's ghost is in the truth image ({ghost.max():.1f} nm); noise off at 0.5 "
                    f"Hz the height follows the contact image to {1e3 * rmse:.0f} pm rms; an action for the wrong "
                    f"line and invalid probabilities are refused; official header and rows pass through untouched")

    try:
        os.remove(path)
        os.rmdir(tmp)
    except OSError:
        pass
    dt = time.perf_counter() - t_all
    if fails:
        print(f"FAILED: {', '.join(fails)} ({dt:.0f} s)")
        return 1
    print(f"all checks passed ({dt:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
