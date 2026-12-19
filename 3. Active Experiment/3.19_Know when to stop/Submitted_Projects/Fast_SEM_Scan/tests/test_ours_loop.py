"""Checks of the closed loop ours.loop (the E12 rule driving a microscope).

On the starter's synthetic demo with the fabricated three-seed cache of test_ours_agreement: the replay
takes every path (accept at the fast scan, accept after the slow scan, no answer) with the decisions of
ours.agreement; a slow image (and its maps) is read from disk only for a field whose fast readings
disagreed; the beam limit stops a scan before it is taken; the command prints the running log and writes
the CSV log; torch is not imported from the cache. The folder backend end to end with real files written
late by another thread: a half-written file, a wrong-size slow scan, a file left from before, a slow file
that is never asked for, a timeout, a STOP file and Ctrl+C. The interface example of the module docstring
runs as written against a stand-in for a vendor library.

On the real cache (skipped without it): the replay of the 12 held-out fields gives E12's decisions,
per-seed fractions, estimates and beam exactly (7.25 x fast, 3 slow scans, 12 accepted), and the replay of
the other microscopes' fast BSE images gives E12's decisions there.
"""

import contextlib
import csv
import io
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("matplotlib")

import cv2  # noqa: E402

from reliable_sem.core import Dataset  # noqa: E402
from reliable_sem.demo import make_demo  # noqa: E402
from ours import agreement, loop, measure  # noqa: E402
from ours.common import REPO_ROOT, cache_dir  # noqa: E402
from test_ours_agreement import write_seed_cache  # noqa: E402

SIDE = 128
SEEDS = agreement.SEEDS
TAU = agreement.NAMED_TAU


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("loop")
    data = root / "demo"
    make_demo(data, side=SIDE)
    write_seed_cache(data, root / "cache")
    return {"root": root, "data": data, "cache": root / "cache"}


def expected(w, roi, tau=TAU):
    """ours.agreement applied directly to the cached maps."""
    ds = Dataset(w["data"])
    region = next(r for r in ds.regions if r["roi"] == roi)
    maps = {v: [np.load(cache_dir(w["cache"], f"outer_{region['specimen']}", k) / f"{roi}__{v}.npy") for k in SEEDS]
            for v in ("bse_low", "bse_high")}
    fast = [agreement.fast_fraction(m)[0] for m in maps["bse_low"]]
    fused = [agreement.fused_fraction(f, s)[0] for f, s in zip(maps["bse_low"], maps["bse_high"])]
    return agreement.decide(fast, fused, tau), fast, fused


def replay(w, fields=None, **kw):
    catalogue = loop.heldout_fields(w["data"])
    scope = loop.ReplayScope(catalogue)
    read = loop.CachedMaps(catalogue, w["data"], w["cache"], w["root"] / "no_other_cache")
    lines = []
    out = loop.run_session(scope, read, fields or list(catalogue), fold_of=lambda f: catalogue[f].fold,
                           say=lines.append, **kw)
    return out, scope, lines


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ replay


@pytest.mark.parametrize("tau", [2.0, 2.5])
def test_replay_follows_the_rule_on_every_field(world, tau):
    out, scope, lines = replay(world, tau=tau)
    paths = set()
    for r in out["fields"]:
        d, fast, fused = expected(world, r["field"], tau)
        assert r["rule_decision"] == d["decision"] and r["slow_scan"] == d["slow_scan"]
        assert r["fast_fractions"] == fast and r["estimate"] == d["final_estimate"]
        assert r["decision"] == ("accept" if d["accepted"] else "no answer")
        assert r["answer"] == (d["final_estimate"] if d["accepted"] else None)
        if d["slow_scan"]:
            assert r["fused_fractions"] == fused
        paths.add(d["decision"])
    assert paths == {"accept_fast", "accept_slow", "abstain"}
    assert out["measured"] == out["n"] == 12 and out["ended"] is None


def test_slow_image_is_read_only_when_requested(world, monkeypatch):
    opened = []
    real_load = np.load

    def spy(file, *a, **k):
        opened.append(Path(file).name)
        return real_load(file, *a, **k)

    monkeypatch.setattr(np, "load", spy)
    out, scope, _ = replay(world)
    slow_fields = {r["field"] for r in out["fields"] if r["slow_scan"]}
    assert slow_fields == {"synthetic_0_1", "synthetic_0_2"}
    assert [v for _, v in scope.reads].count("bse_low") == 12
    assert {f for f, v in scope.reads if v == "bse_high"} == slow_fields  # the images, through the Replay
    high_files = {name.split("__")[0] for name in opened if name.endswith("__bse_high.npy")}
    assert high_files == slow_fields  # images and cached maps of the slow scan: only for those fields
    assert not [name for name in opened if name.split("__")[-1].startswith("se_")]  # no SE image is ever read
    labels = Dataset(world["data"]).path / "labels"
    assert not [n for n in opened if (labels / n).exists() and n.endswith(".npy") and "__" not in n]


def test_beam_is_charged_per_scan_and_totals(world):
    out, _, lines = replay(world)
    ds = Dataset(world["data"])
    cost = {r["roi"]: {v: r["views"][v]["dwell_s"] * SIDE * SIDE for v in ("bse_low", "bse_high")}
            for r in ds.regions}
    spent = sum(cost[r["field"]]["bse_low"] + (cost[r["field"]]["bse_high"] if r["slow_scan"] else 0)
                for r in out["fields"])
    fast = sum(c["bse_low"] for c in cost.values())
    always = sum(c["bse_low"] + c["bse_high"] for c in cost.values())
    assert out["beam_s"] == pytest.approx(spent) and out["always_slow_s"] == pytest.approx(always)
    assert out["beam_x_fast"] == pytest.approx(spent / fast) and out["slow_scans"] == 2
    assert any(x.startswith(f"beam: {spent:.2f} s = {spent / fast:.2f} x the fast scans; always slow: {always:.2f} s = "
                            f"{always / fast:.2f} x") for x in lines)


def test_beam_limit_keeps_the_slow_scan_from_being_taken(world):
    fields = ["synthetic_0_1", "synthetic_0_0", "synthetic_0_2"]
    out, scope, lines = replay(world, fields=fields, beam_limit_s=0.025)
    r1, r0, r2 = out["fields"]
    assert r1["decision"] == "no answer" and r1["rule_decision"] == "abstain_no_slow_image"
    assert r1["why"] == "beam limit" and not r1["slow_scan"]
    assert r0["decision"] == "accept"  # a cheap fast scan still fits
    assert ("synthetic_0_1", "bse_high") not in scope.reads and ("synthetic_0_2", "bse_high") not in scope.reads
    assert out["beam_s"] <= 0.025 and out["slow_scans"] == 0 and r2["why"] == "beam limit"
    assert any(x.strip().startswith("not taken slow BSE scan (bse_high), beam 0.16 s: the session would reach")
               for x in lines)
    assert sum(x.strip() == loop.DOTS for x in lines) == 2
    out, scope, lines = replay(world, fields=["synthetic_0_0"], beam_limit_s=0.001)  # even the fast scan is over
    assert out["fields"][0]["decision"] == "no answer" and scope.reads == []
    assert out["fields"][0]["rule_decision"] == "not measured"


def test_command_prints_the_running_log_and_writes_the_csv(world, tmp_path, capsys):
    log = tmp_path / "log.csv"
    code = loop.main(["--from-cache", "--data", str(world["data"]), "--cache-root", str(world["cache"]),
                      "--log", str(log), "--fields", "synthetic_0_0", "synthetic_0_1", "synthetic_0_2"])
    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    assert lines[0].startswith("closed loop on the simulated microscope") and lines[1].startswith("maps: cached")
    assert lines[2].startswith("rule: E12 (ours.agreement), limit 2.5 pp.")
    assert "[1/3] synthetic_0_0  (held-out specimen synthetic_0; models outer_synthetic_0)" in lines
    body = "\n".join(lines)
    assert re.search(r"readings  [\d. ]+ %   range \d\.\d\d pp is within the 2\.5 pp limit\n +ACCEPT ", body)
    assert re.search(r"fused     [\d. ]+ %   range \d\.\d\d pp is above the 2\.5 pp limit\n +NO ANSWER \(the fused "
                     r"readings still disagree\)\n +next: a person marks 100 dots on this field \(tools/dot_check\)",
                     body)
    tail = lines[-6:]
    assert tail[0] == "done: 3 of 3 fields; 2 answers (1 at the fast scan, 1 after the slow scan); 1 without an answer"
    assert tail[1] == "slow scans taken: 2 of 3 fields" and tail[2].startswith("beam: ")
    assert tail[3] == "without an answer: synthetic_0_2 (the fused readings still disagree)"
    assert tail[4] == "next: a person marks 100 dots on each of them (tools/dot_check)"
    assert lines[-1] == f"wrote {log.as_posix()} (5 rows)"
    rows = read_csv(log)
    assert tuple(rows[0]) == loop.LOG_FIELDS and len(rows) == 5
    assert [(r["field"], r["view"], r["decision"]) for r in rows] == [
        ("synthetic_0_0", "bse_low", "accept"), ("synthetic_0_1", "bse_low", "request bse_high"),
        ("synthetic_0_1", "bse_high", "accept"), ("synthetic_0_2", "bse_low", "request bse_high"),
        ("synthetic_0_2", "bse_high", "no answer")]
    d, fast, fused = expected(world, "synthetic_0_1")
    assert [float(rows[2][f"reading_seed{k}"]) for k in SEEDS] == fused
    assert float(rows[2]["answer"]) == d["final_estimate"] and rows[4]["answer"] == ""
    assert rows[4]["rule_decision"] == "abstain" and rows[3]["rule_decision"] == ""


def test_options_are_refused_where_they_do_not_apply(world, tmp_path):
    base = ["--data", str(world["data"]), "--cache-root", str(world["cache"]), "--log", str(tmp_path / "x.csv")]
    bad = [(["--from-cache", "--fold", "outer_synthetic_0"], "only with --folder"),
           (["--from-cache", "--timeout", "5"], "only with --folder"),
           (["--from-cache", "--tau", "-1"], "a range in pp"),
           (["--from-cache", "--beam-limit", "0"], "more than 0"),
           (["--from-cache", "--fields", "nowhere"], "unknown field"),
           (["--from-cache", "--fields", "synthetic_0_0", "synthetic_0_0"], "named twice"),
           (["--folder", str(tmp_path), "--fold", "outer_synthetic_0"], "--fields is required"),
           (["--folder", str(tmp_path), "--fields", "a"], "--fold is required"),
           (["--folder", str(tmp_path), "--fields", "a/b", "--fold", "outer_synthetic_0"], "file names"),
           (["--folder", str(tmp_path), "--fields", "a", "--fold", "outer_x", "--from-cache"], "for the replay")]
    for args, message in bad:
        with pytest.raises(SystemExit, match=message):
            loop.main([*args, *base])


def test_from_cache_never_imports_torch(world, tmp_path):
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from ours import loop; loop.main(sys.argv[2:]); "
            "print('TORCH', sorted(m for m in sys.modules if m.split('.')[0] == 'torch'))")
    done = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT / "src"), "--from-cache", "--data",
                           str(world["data"]), "--cache-root", str(world["cache"]), "--log", str(tmp_path / "l.csv")],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "TORCH []"


# ------------------------------------------------------------------ folder


class ByImage:
    """Reader for the folder tests: the cached maps of the demo image a file holds (found by its bytes)."""

    def __init__(self, w):
        self.lookup, self.calls, self.cache = {}, [], w["cache"]
        ds = Dataset(w["data"])
        for held, _, test in ds.folds():
            for r in test:
                for v in ("bse_low", "bse_high"):
                    self.lookup[ds.image(r["roi"], v).tobytes()] = (r["roi"], v, f"outer_{held}")

    def __call__(self, field, view, image):
        roi, v, fold = self.lookup[np.asarray(image).tobytes()]
        assert v == view
        self.calls.append((field, view, roi))
        return [np.load(cache_dir(self.cache, fold, k) / f"{roi}__{v}.npy") for k in SEEDS]

    def describe(self):
        return "test reader"

    def close(self):
        pass


def encoded(image, ext=".png") -> bytes:
    ok, buf = cv2.imencode(ext, image)
    assert ok
    return buf.tobytes()


def png(image) -> bytes:
    return encoded(image, ".png")


def npy(image) -> bytes:
    buf = io.BytesIO()
    np.save(buf, image)
    return buf.getvalue()


class Operator:
    """Another thread playing the person at the SEM: when the loop asks for a scan (a 'save it as' line),
    it runs the planned action for that file after a delay, as a person saving a scan would."""

    def __init__(self, plan):
        self.plan, self.lines, self.threads, self.asked = plan, [], [], []

    def say(self, line):
        self.lines.append(line)
        m = re.search(r"save it as (\S+)\.tif", line)
        if m:
            stem = Path(m.group(1))
            self.asked.append(stem.name)
            action = self.plan.get(stem.name)
            if action:
                t = threading.Thread(target=action, args=(stem,), daemon=True)
                t.start()
                self.threads.append(t)

    def join(self):
        for t in self.threads:
            t.join(10)


def later(delay, *steps):
    """An action: after delay s, each (suffix, bytes, pause) step writes bytes (append if suffix starts
    with '+'), then pauses."""
    def act(stem):
        time.sleep(delay)
        for suffix, data, pause in steps:
            path = stem.with_name(stem.name + suffix.lstrip("+"))
            with path.open("ab" if suffix.startswith("+") else "wb") as f:
                f.write(data)
            time.sleep(pause)
    return act


def folder_session(w, tmp_path, fields, plan, timeout=8.0, **kw):
    op = Operator(plan)
    scope = loop.FolderScope(tmp_path / "scans", {"bse_low": 3e-7, "bse_high": 1e-5}, timeout_s=timeout, poll_s=0.02,
                             settle_s=0.15, say=op.say)
    read = ByImage(w)
    out = loop.run_session(scope, read, fields, fold_of=lambda f: "outer_synthetic_0", log=tmp_path / "log.csv",
                           backend="folder", say=op.say, **kw)
    op.join()
    return out, scope, read, op


def test_folder_end_to_end_with_late_files(world, tmp_path):
    ds = Dataset(world["data"])
    im = {roi: {v: ds.image(roi, v) for v in ("bse_low", "bse_high")}
          for roi in ("synthetic_0_0", "synthetic_0_1", "synthetic_0_2")}
    scans = tmp_path / "scans"
    scans.mkdir()
    (scans / "p0__bse_high.png").write_bytes(png(im["synthetic_0_0"]["bse_high"]))  # there, never asked for
    stale = scans / "p2__bse_low.npy"
    np.save(stale, im["synthetic_0_1"]["bse_low"])  # left from before: must not be used as it is
    half = png(im["synthetic_0_1"]["bse_low"])
    small = cv2.resize(im["synthetic_0_1"]["bse_high"], (100, 100), interpolation=cv2.INTER_AREA)
    plan = {
        "p0__bse_low": later(0.4, (".png", png(im["synthetic_0_0"]["bse_low"]), 0)),
        "p1__bse_low": later(0.2, (".png", half[: len(half) // 2], 0.6), ("+.png", half[len(half) // 2:], 0)),
        "p1__bse_high": later(0.2, (".tif", encoded(small, ".tif"), 0.6),
                              (".tif", encoded(im["synthetic_0_1"]["bse_high"], ".tif"), 0)),
        "p2__bse_low": later(0.3, (".npy", npy(im["synthetic_0_2"]["bse_low"]), 0)),
        "p2__bse_high": later(0.2, (".png", png(im["synthetic_0_2"]["bse_high"]), 0)),
    }
    t0 = time.monotonic()
    out, scope, read, op = folder_session(world, tmp_path, ["p0", "p1", "p2"], plan)
    took = time.monotonic() - t0
    assert out["ended"] is None and out["measured"] == 3
    assert op.asked == ["p0__bse_low", "p1__bse_low", "p1__bse_high", "p2__bse_low", "p2__bse_high"]
    r0, r1, r2 = out["fields"]
    for r, roi in ((r0, "synthetic_0_0"), (r1, "synthetic_0_1"), (r2, "synthetic_0_2")):
        d, fast, fused = expected(world, roi)
        assert r["rule_decision"] == d["decision"] and r["fast_fractions"] == fast and r["estimate"] == d["final_estimate"]
    assert (r0["decision"], r1["decision"], r2["decision"]) == ("accept", "accept", "no answer")
    assert scans / "p0__bse_high.png" not in scope.opened  # the slow file of p0 was there but never asked for
    assert [c[:2] for c in read.calls] == [("p0", "bse_low"), ("p1", "bse_low"), ("p1", "bse_high"),
                                          ("p2", "bse_low"), ("p2", "bse_high")]
    assert read.calls[3][2] == "synthetic_0_2"  # the new p2 file, not the stale one
    text = "\n".join(op.lines)
    assert "note: p2__bse_low.npy was there before; it is used only once saved again" in text
    assert re.search(r"cannot use it: refusing \S+p1__bse_low\.png: could not be read as an image \(still being "
                     r"written\? save it again\)", text)  # the half-written file, reported once
    assert text.count("p1__bse_low.png: could not be read") == 1
    assert ("cannot use it: p1__bse_high.tif is 100 x 100 px, but the fast scan of p1 was 128 x 128 px; save the "
            "slow scan of the same field at the same size") in text
    assert "please take the SLOW BSE scan (bse_high; dwell 10 microseconds per pixel) of the same field, at the fast " \
           "scan's magnification and size (128 x 128 px)" in text
    assert loop.DOTS in text and took < 30
    beam = 3e-7 * SIDE * SIDE * 3 + 1e-5 * SIDE * SIDE * 2
    assert out["beam_s"] == pytest.approx(beam)
    rows = read_csv(tmp_path / "log.csv")
    assert [r["image"].rsplit("/", 1)[-1] for r in rows] == ["p0__bse_low.png", "p1__bse_low.png", "p1__bse_high.tif",
                                                             "p2__bse_low.npy", "p2__bse_high.png"]


def test_folder_timeout_ends_the_session_cleanly(world, tmp_path):
    ds = Dataset(world["data"])
    plan = {"q0__bse_low": later(0.1, (".png", png(ds.image("synthetic_0_0", "bse_low")), 0))}
    out, scope, read, op = folder_session(world, tmp_path, ["q0", "q1", "q2"], plan, timeout=0.6)
    assert out["measured"] == 2 and out["fields"][0]["decision"] == "accept"
    assert out["fields"][1]["rule_decision"] == "stopped" and out["fields"][1]["decision"] == "no answer"
    assert out["ended"].startswith("timed out after 0.6 s waiting for") and out["not_measured"] == ["q2"]
    assert out["lines"][-2] == (f"ended early: {out['ended']}; not measured: q2 (run again with --fields q2)")
    rows = read_csv(tmp_path / "log.csv")
    assert [(r["field"], r["view"], r["scan_taken"], r["decision"]) for r in rows] == [
        ("q0", "bse_low", "True", "accept"), ("q1", "bse_low", "False", "no answer")]
    assert rows[1]["reason"].startswith("session ended while waiting for the fast BSE scan: timed out")


def test_folder_stop_file_keeps_what_was_measured(world, tmp_path):
    ds = Dataset(world["data"])
    scans = tmp_path / "scans"

    def stop(stem):
        time.sleep(0.3)
        (scans / "STOP").write_text("")

    plan = {"s0__bse_low": later(0.1, (".png", png(ds.image("synthetic_0_1", "bse_low")), 0)), "s0__bse_high": stop}
    out, scope, read, op = folder_session(world, tmp_path, ["s0", "s1"], plan)
    assert out["ended"] == f"{(scans / 'STOP').as_posix()} found" and out["measured"] == 1
    r = out["fields"][0]
    assert r["rule_decision"] == "stopped" and r["fast_fractions"] == expected(world, "synthetic_0_1")[1]
    assert r["beam_s"] == pytest.approx(3e-7 * SIDE * SIDE)
    rows = read_csv(tmp_path / "log.csv")
    assert [(x["view"], x["scan_taken"], x["decision"]) for x in rows] == [
        ("bse_low", "True", "request bse_high"), ("bse_high", "False", "no answer")]
    assert "STOPPED" in "\n".join(op.lines)


def test_folder_refuses_a_stop_file_left_from_before(tmp_path):
    (tmp_path / "STOP").write_text("")
    with pytest.raises(SystemExit, match="is there from before; delete it to start a session"):
        loop.FolderScope(tmp_path)


def test_folder_reports_a_colour_image_and_waits(world, tmp_path):
    ds = Dataset(world["data"])
    grey = ds.image("synthetic_0_0", "bse_low")
    colour = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    plan = {"c0__bse_low": later(0.1, (".png", png(colour), 0.5), (".png", png(grey), 0))}
    out, scope, read, op = folder_session(world, tmp_path, ["c0"], plan)
    text = "\n".join(op.lines)
    assert out["fields"][0]["decision"] == "accept"
    assert "not a 2-D grayscale image (array shape (128, 128, 3)); save it with one grey channel, 8 or 16 bit " \
           "(save it again)" in text and "still being written" not in text


def test_ctrl_c_ends_the_session_cleanly(world, tmp_path):
    class Interrupted:
        def beam(self, field, view):
            return None

        def acquire(self, field, view):
            raise KeyboardInterrupt

    lines = []
    out = loop.run_session(Interrupted(), ByImage(world), ["a", "b"], fold_of=lambda f: "outer_synthetic_0",
                           log=tmp_path / "log.csv", say=lines.append)
    assert out["ended"] == "stopped with Ctrl+C" and out["not_measured"] == ["b"]
    assert read_csv(tmp_path / "log.csv")[0]["rule_decision"] == "stopped"


def test_folder_main_exit_code_on_timeout(world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(loop, "ModelMaps", lambda *a, **k: ByImage(world))
    code = loop.main(["--folder", str(tmp_path / "f"), "--fields", "z0", "--fold", "outer_synthetic_0", "--timeout",
                      "0.3", "--poll", "0.05", "--log", str(tmp_path / "l.csv")])
    out = capsys.readouterr().out
    assert code == loop.EARLY_EXIT and "ended early: timed out after 0.3 s" in out
    assert "please take the FAST BSE scan (bse_low; short dwell)" in out


# ------------------------------------------------------- your own microscope


def docstring_example() -> str:
    doc = loop.__doc__
    start = doc.index("    from ours import loop")
    end = doc.index('loop.run(MySEM(api), ["pos01", "pos02"], fold="outer_AsCast")')
    end = doc.index("\n", end)
    return "\n".join(line[4:] for line in doc[start:end].splitlines())


def test_the_interface_example_runs_as_written(tmp_path, monkeypatch):
    code = docstring_example()
    assert 9 <= len([x for x in code.splitlines() if x.strip()]) <= 14  # about ten lines

    class StubPredictor:  # the three trainings, without a GPU
        def __init__(self, final_path, fold, seed, device="cuda", tta_batch=4):
            self.path, self.seed, self.training_rois = Path(final_path), seed, ()

        def __call__(self, image):
            return ((np.asarray(image, np.float32) / 255 > 0.5 + 0.004 * self.seed).astype(np.float16)), {}

        def close(self):
            pass

    calls = []

    class VendorAPI:  # stands in for a vendor's library
        def move_to(self, field):
            calls.append(("move_to", field))

        def grab(self, detector, dwell, size):
            calls.append(("grab", detector, dwell, size))
            rng = np.random.default_rng(len(calls))
            return (rng.random(size) * 255).astype(np.uint8)

    monkeypatch.setattr(measure, "ModelPredictor", StubPredictor)
    lines = []
    real_run = loop.run
    monkeypatch.setattr(loop, "run", lambda *a, **k: real_run(*a, **{**k, "say": lines.append,
                                                                     "log": tmp_path / "own.csv"}))
    namespace = {"api": VendorAPI()}
    exec(compile(code, "loop-docstring-example", "exec"), namespace)
    assert [c for c in calls if c[0] == "move_to"][:1] == [("move_to", "pos01")]
    assert ("grab", "BSE", 3e-7, (1024, 1024)) in calls
    assert any(x.startswith("done: 2 of 2 fields") for x in lines)
    rows = read_csv(tmp_path / "own.csv")
    assert rows[0]["field"] == "pos01" and float(rows[0]["scan_beam_s"]) == pytest.approx(3e-7 * 1024 * 1024)
    assert rows[0]["fold"] == "outer_AsCast" and rows[0]["backend"] == "MySEM"


def test_a_scan_that_is_not_a_grey_image_is_refused(world):
    class RGB:
        def beam(self, field, view):
            return 0.1

        def acquire(self, field, view):
            return loop.Scan(np.zeros((128, 128, 3), np.uint8), 0.1)

    with pytest.raises(SystemExit, match="expected a 2-D 8- or 16-bit grey image"):
        loop.run_session(RGB(), ByImage(world), ["a"], fold_of=lambda f: "x", say=lambda s: None)


# --------------------------------------------------------- the real cache


E12 = REPO_ROOT / "results" / "e12_seed_agreement_rule"
REAL = {"data": REPO_ROOT / "data" / "processed", "cache": REPO_ROOT / "cache" / "probs",
        "other_cache": REPO_ROOT / "cache" / "other_sem", "manifest": REPO_ROOT / "results" / "other_sem" / "manifest.csv",
        "images": REPO_ROOT / "data" / "other_sem" / "raw" / "Images"}


def real_ready():
    if not (E12 / "main_fields_rows.csv").is_file() or not (REAL["data"] / "index.json").is_file():
        return False
    return all((REAL["cache"] / f / f"seed{k}" / "meta.json").is_file()
               for f in ("outer_AsCast", "outer_Q980_0h_WC", "outer_Q980_9h_AC") for k in SEEDS)


def real_session(fields, tau=TAU, **kw):
    scope = loop.ReplayScope(fields)
    read = loop.CachedMaps(fields, REAL["data"], REAL["cache"], REAL["other_cache"])
    lines = []
    out = loop.run_session(scope, read, list(fields), fold_of=lambda f: fields[f].fold, tau=tau, say=lines.append, **kw)
    return out, scope, lines


@pytest.mark.skipif(not real_ready(), reason="needs data/processed, cache/probs/outer_*/seed0-2 and the E12 results")
@pytest.mark.parametrize("tau", [1.0, 2.5])
def test_replay_of_the_12_fields_is_e12(tau, tmp_path):
    rows = [r for r in read_csv(E12 / "main_fields_rows.csv") if float(r["tau_pp"]) == tau]
    assert len(rows) == 12
    out, scope, lines = real_session(loop.heldout_fields(REAL["data"]), tau, log=tmp_path / "log.csv")
    got = {r["field"]: r for r in out["fields"]}
    assert sorted(got) == sorted(r["roi"] for r in rows)
    for row in rows:
        r = got[row["roi"]]
        assert r["rule_decision"] == row["decision"], row["roi"]
        assert str(r["slow_scan"]) == row["slow_scan"] and str(r["decision"] == "accept") == row["accepted"]
        assert r["fast_fractions"] == [float(row[f"fast_fraction_seed{k}"]) for k in SEEDS]
        assert r["fast_range_pp"] == float(row["fast_range_pp"])
        if r["slow_scan"]:
            assert r["fused_fractions"] == [float(row[f"fused_fraction_seed{k}"]) for k in SEEDS]
            assert r["fused_modes"] == [row[f"fused_mode_seed{k}"] for k in SEEDS]
            assert r["fused_range_pp"] == float(row["fused_range_pp"])
        assert r["estimate"] == float(row["final_estimate"])
        assert r["beam_s"] * 1e6 == pytest.approx(float(row["cost_charged"]), rel=1e-12)
        assert r["always_slow_s"] * 1e6 == pytest.approx(float(row["cost_fast"]) + float(row["cost_slow"]), rel=1e-12)
    raw = sum(float(r["cost_charged"]) for r in rows) / sum(float(r["cost_fast"]) for r in rows)
    assert out["beam_x_fast"] == pytest.approx(raw, rel=1e-12)
    assert {r["field"] for r in out["fields"] if r["slow_scan"]} == {r["roi"] for r in rows if r["slow_scan"] == "True"}
    assert all(v == "bse_low" or f in {r["roi"] for r in rows if r["slow_scan"] == "True"} for f, v in scope.reads)
    if tau == TAU:
        assert (out["accepted"], out["accepted_fast"], out["slow_scans"], out["no_answer"]) == (12, 9, 3, 0)
        assert round(out["beam_x_fast"], 2) == 7.25 and round(out["always_x_fast"], 2) == 26.00
        assert "beam: 36.49 s = 7.25 x the fast scans; always slow: 130.86 s = 26.00 x; this run used 28 % of it" in lines


@pytest.mark.skipif(not (real_ready() and REAL["manifest"].is_file() and (E12 / "other_sem_fast_bse_rows.csv").is_file()
                         and REAL["other_cache"].is_dir()),
                    reason="needs the other-microscope manifest, images, cached maps and E12 rows")
def test_replay_of_the_other_microscopes_is_e12():
    rows = [r for r in read_csv(E12 / "other_sem_fast_bse_rows.csv") if float(r["tau_pp"]) == TAU]
    fields = loop.other_sem_fields(REAL["manifest"], REAL["images"])
    assert len(fields) == len(rows) == 35
    out, scope, lines = real_session(fields)
    got = {(fields[r["field"]].region["views"]["bse_low"]["file_id"], fields[r["field"]].region["views"]["bse_high"]
            ["file_id"]): r for r in out["fields"]}
    for row in rows:
        fid, sfid = (int(x) for x in row["item"].split("+"))
        r = got[(fid, sfid)]
        assert r["rule_decision"] == row["decision"]
        assert r["fast_fractions"] == [float(row[f"fast_fraction_seed{k}"]) for k in SEEDS]
        assert r["estimate"] == float(row["final_estimate"])
        assert r["beam_s"] * 1e6 == pytest.approx(float(row["cost_charged"]), rel=1e-9)
    assert (out["accepted_fast"], out["accepted_slow"], out["no_answer"], out["slow_scans"]) == (19, 8, 8, 16)
