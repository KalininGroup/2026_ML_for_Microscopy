"""Command line of the viewer. From the repo root, for a whole session (folder with scan_000.jsonl, ...):

    conda run -n microhack python -m copilot.viewer --session FOLDER                     play it in a window
    conda run -n microhack python -m copilot.viewer --session FOLDER --out session.mp4   video, 1920 x 1080 (needs ffmpeg;
                                        without it PNG frames, a GIF and the ffmpeg command). Also .gif, .png, or a folder
    conda run -n microhack python -m copilot.viewer --session FOLDER --stills FOLDER2    PNG files for slides
    conda run -n microhack python -m copilot.viewer --session FOLDER --follow            live, beside a running scan
Add `--agent agent.jsonl` (Claude Code transcript) to show the agent's own words, marked as such. Speed: `--speedup`
(instrument seconds per video second, default 8), `--slow` (factor before a tip event, default 4), `--pause` (seconds
shown before and with a decision, default 4 8: the log does not hold the real length).

For a single log (version 1):

    conda run -n microhack python -m copilot.viewer scan.jsonl                 replay in a window
    conda run -n microhack python -m copilot.viewer scan.jsonl --out scan.png  final frame as an image
    conda run -n microhack python -m copilot.viewer scan.jsonl --out scan.gif  animation (--every, --fps)
    conda run -n microhack python -m copilot.viewer scan.jsonl --follow        follow a log that is still growing
    conda run -n microhack python -m copilot.viewer --demo                     write a demo log to a temp file, show it
    conda run -n microhack python -m copilot.viewer --demo --follow            demo scan written in real time (--speedup)
    conda run -n microhack python -m copilot.viewer --selfcheck                headless test, ends with "all checks passed"

The self-check uses the Agg backend (no window), writes its log and PNG files to a new temp folder, prints
their paths and leaves them there.
"""
from __future__ import annotations

import argparse
import copy
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np


def _same_state(a, b) -> bool:
    """Two ScanViews hold the same scan state (NaN equal to NaN)."""
    arrays = ("height_trace", "height_retrace", "error_trace", "error_retrace", "t_start_s", "line_duration_s",
              "p_event", "class_probs", "quality_general", "quality_tip")
    return (a.header == b.header and a.lines_done == b.lines_done and a.end == b.end
            and all(np.array_equal(getattr(a, n), getattr(b, n), equal_nan=True) for n in arrays)
            and a.tips == b.tips and a.stripe_state == b.stripe_state and a.events == b.events
            and a.quality == b.quality and a.messages == b.messages and a.commands == b.commands
            and len(a.actions) == len(b.actions))


def _gids(fig, gid: str) -> list:
    return fig.findobj(lambda artist: artist.get_gid() == gid)


def _axes(fig) -> dict:
    return {ax.get_label(): ax for ax in fig.axes}


def _panel_std(image: np.ndarray, ax) -> float:
    """Pixel standard deviation of a saved frame inside the box of `ax`."""
    box = ax.get_position()
    h, w = image.shape[:2]
    rows = slice(int((1 - box.y1) * h), max(int((1 - box.y0) * h), int((1 - box.y1) * h) + 1))
    cols = slice(int(box.x0 * w), max(int(box.x1 * w), int(box.x0 * w) + 1))
    return float(image[rows, cols, :3].std())


def selfcheck() -> int:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.image import imread

    from copilot import contracts as c
    from copilot.log import LogFollower, LogWriter
    from copilot.viewer.demo_log import write_demo_log
    from copilot.viewer.replay import draw, follow, replay, view_at
    from copilot.viewer.scan_view import ScanView

    t_all = time.perf_counter()
    fails: list[str] = []

    def report(tag: str, ok: bool, text: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    tmp = Path(tempfile.mkdtemp(prefix="copilot_viewer_selfcheck_"))

    # (a) demo log, followed while it is written ---------------------------------------------------------------
    ny, nx = 96, 128
    change = round(0.45 * ny)
    stages = {"before": change - 3, "after": change + 3, "finished": ny - 1}
    log_path = tmp / "demo.jsonl"
    follower, live, snaps = LogFollower(log_path), ScanView(), {}

    def on_line(y: int) -> None:
        live.update(follower.poll())
        for name, k in stages.items():
            if y == k:
                snaps[name] = copy.deepcopy(live)

    truth = write_demo_log(log_path, n_lines=ny, n_px=nx, seed=1, on_line=on_line)
    live.update(follower.poll())
    view = ScanView.from_log(log_path)
    ev = view.events
    ok = (truth["change_line"] == change and truth["event_line"] == stages["after"] and len(ev) == 1
          and ev[0].line == stages["after"] and ev[0].onset_line == change and ev[0].kind == "double_tip"
          and ev[0].tip_before == truth["tip_before"] == c.NOMINAL_TIP and ev[0].tip_after == truth["tip_after"]
          and view.tip == truth["tip_after"] and view.tips[change - 1] == c.NOMINAL_TIP
          and view.lines_done == ny and view.end == c.ScanEnd(ny) and _same_state(live, view)
          and np.nanmax(view.p_event[:change]) < 0.1 and view.p_event[stages["after"]] >= 0.8
          and np.nanmin(view.quality_tip[:change]) > 0.9 and view.quality_tip[-1] < 0.6
          and view.quality[-1].alarm and not view.quality[change].alarm and len(view.messages) == 4
          and np.isfinite(view.error_trace).all() and float(np.ptp(view.height_trace)) > 5.0)
    report("a", ok, f"demo log {ny} x {nx} px ({log_path.stat().st_size / 1e3:.0f} kB, surface "
                    f"'{truth['surface_kind']}'): tip changes at line {truth['change_line']}, one double-tip event "
                    f"at line {truth['event_line']} with tip before and after, p_event low before and high after, "
                    f"tip quality drops below the goal with alarm, 4 messages, end record; a follower polled "
                    f"after every line ends in the same state as reading the finished file")

    # (b) upto_line == what a follower had at that line -------------------------------------------------------
    ok = len(snaps) == 3 and all(_same_state(view_at(view, k), snaps[name]) for name, k in stages.items()
                                 if name != "finished")
    ok &= view_at(view, ny - 1) is view and view_at(view, None) is view
    cut = view_at(view, stages["before"])
    ok &= (cut.lines_done == stages["before"] + 1 and cut.end is None and not cut.events
           and bool(np.isnan(cut.height_trace[stages["before"] + 1:]).all()) and view.lines_done == ny
           and view.end is not None and len(view.events) == 1)
    report("b", ok, f"view_at(view, k) for k = {stages['before']} and {stages['after']} equals the state the "
                    f"follower had after those lines (images, curves, tips, events, quality, messages); the "
                    f"finished view is not changed by it")

    # (c) three frames -----------------------------------------------------------------------------------------
    pngs: list[Path] = []
    parts: dict[str, bool] = {}
    for name, k in stages.items():
        fig = draw(view, upto_line=k)
        png = tmp / f"frame_{name}_line{k:03d}.png"
        fig.savefig(png, dpi=150)
        pngs.append(png)
        img = imread(png)
        axes = _axes(fig)
        had_event = name != "before"
        parts[f"{name}: file 1920 x 1080 and not blank"] = (png.stat().st_size > 20_000 and img.shape[:2] == (1080, 1920)
                                                           and float(img[..., :3].std()) > 0.05)
        want = {"height", "error", "p_event", "quality", "tip"} | ({"tip_before"} if had_event else set())
        parts[f"{name}: panels"] = (want <= set(axes) and ("tip_before" in axes) == had_event
                                    and "height_retrace" not in axes)
        parts[f"{name}: no empty panel"] = all(_panel_std(img, axes[n]) > 0.02 for n in want if n in axes)
        parts[f"{name}: event marker"] = (len(_gids(fig, "event_marker")) == (4 if had_event else 0)
                                          and len(_gids(fig, "no_tip_before")) == (0 if had_event else 1))
        texts = [t.get_text() for t in _gids(fig, "event_text")]
        parts[f"{name}: event class"] = texts == ([f"double tip, line {stages['after']}"] if had_event else [])
        shown = axes["height"].images[0].get_array()
        blank = np.ma.getmaskarray(shown).all(axis=1)
        parts[f"{name}: later lines blank"] = bool(blank[k + 1:].all() and not blank[:k + 1].any())
        if had_event:
            line = _gids(fig, "event_marker")[0]
            parts[f"{name}: marker at the event line"] = (line.axes is axes["height"] and abs(
                float(line.get_ydata()[0]) - (stages["after"] + 0.5) * truth["pixel_size_nm"]) < 1e-9)
            parts[f"{name}: same view, same box"] = (
                (axes["tip"].elev, axes["tip"].azim) == (axes["tip_before"].elev, axes["tip_before"].azim)
                and axes["tip"].get_zlim() == axes["tip_before"].get_zlim())
        status = _gids(fig, "status")[0].get_text()
        count = _gids(fig, "line_count")[0].get_text()
        parts[f"{name}: text"] = (count == f"line {k + 1} of {ny}" and _gids(fig, "scan_id")[0].get_text() == "Scan demo-1"
                                  and status.endswith("finished (complete)" if name == "finished" else "scanning")
                                  and status.startswith("quality alarm") == (name == "finished")
                                  and _gids(fig, "clock")[0].get_text().startswith("t = ")
                                  and 1 <= len(_gids(fig, "message")) <= 3)
    ok = all(parts.values())
    if not ok:
        print("     failed parts:", "; ".join(n for n, good in parts.items() if not good))
    report("c", ok, "frames before the event, at the event line and at the end: PNG written and not blank, no "
                    "empty panel, event marker (2 images, 2 curve panels), event class text and second tip panel "
                    "only from the event on, later lines blank, status text")

    # (d) a log with heights only (official rows), unfinished; and no header at all ------------------------------
    bare_path = tmp / "heights_only.jsonl"
    header = c.ScanHeader(scan_id="heights-only", n_lines=ny, n_px=nx, pixel_size_nm=truth["pixel_size_nm"],
                          source="auburn_official")
    n_part = 60
    with LogWriter(bare_path, header) as log:
        for y in range(n_part):
            log.write(c.LineRecord.official(y, view.height_trace[y], view.height_retrace[y], header.pixel_size_nm))
    bare = ScanView.from_log(bare_path)
    fig = draw(bare)
    png = tmp / "frame_heights_only.png"
    fig.savefig(png, dpi=150)
    pngs.append(png)
    img = imread(png)
    axes = _axes(fig)
    title = _gids(fig, "tip_title")[0].get_text()
    ok = (bare.lines_done == n_part and bare.tip is None and not np.isfinite(bare.error_trace).any()
          and {"height", "height_retrace", "tip"} <= set(axes) and not {"error", "p_event", "quality", "tip_before"} & set(axes)
          and len(_gids(fig, "no_curves")) == 1 and title.startswith("Nominal tip") and not _gids(fig, "event_marker")
          and all(_panel_std(img, axes[n]) > 0.02 for n in ("height", "height_retrace", "tip"))
          and _gids(fig, "status")[0].get_text() == "scanning" and _gids(fig, "clock")[0].get_text() == "no instrument clock")
    empty = draw(ScanView())
    ok &= len(_gids(empty, "waiting")) == 1 and not empty.axes
    fig = draw(view, fig, upto_line=5)                     # reuse of a figure starts from a clean one
    ok &= set(_axes(fig)) >= {"height", "error", "p_event", "quality", "tip"} and "height_retrace" not in _axes(fig)
    report("d", ok, f"log of {n_part} LineRecord.official rows (no error channel, no tracker, no end) draws: both "
                    f"height images, nominal tip labelled as such, note instead of curves; a view without header "
                    f"draws a waiting note; a figure can be reused")

    # (e) replay to PNG and GIF ----------------------------------------------------------------------------------
    out_png = replay(log_path, out=tmp / "replay_final.png")
    t0 = time.perf_counter()
    out_gif = replay(log_path, out=tmp / "replay.gif", every=16, fps=4)
    dt_gif = time.perf_counter() - t0
    try:
        from PIL import Image
        with Image.open(out_gif) as gif:
            n_frames, size = gif.n_frames, gif.size
        ok = out_gif.suffix == ".gif" and n_frames >= 6 and size == (1024, 576)
        what = f"GIF with {n_frames} frames, {size[0]} x {size[1]} px, {out_gif.stat().st_size / 1e3:.0f} kB"
    except ImportError:
        ok = out_gif.is_dir() and len(list(out_gif.glob("frame_*.png"))) == 6
        what = "no Pillow: 6 PNG frames in a folder"
    ok &= out_png.is_file() and float(imread(out_png)[..., :3].std()) > 0.05
    pngs.append(out_png)
    report("e", ok, f"replay(out=.png) writes the final frame; replay(out=.gif, every=16) writes a {what} "
                    f"({dt_gif:.1f} s)")

    # (f) follow a log that is being written ---------------------------------------------------------------------
    live_path = tmp / "live.jsonl"
    writer = threading.Thread(target=write_demo_log, args=(live_path,), daemon=True,
                              kwargs=dict(n_lines=40, n_px=64, seed=2, realtime=True, speedup=25.0))
    t0 = time.perf_counter()
    writer.start()
    followed = follow(live_path, interval_s=0.05, timeout_s=20.0)
    dt_follow = time.perf_counter() - t0
    writer.join(timeout=20.0)
    ok = (not writer.is_alive() and followed.end == c.ScanEnd(40) and followed.lines_done == 40
          and _same_state(followed, ScanView.from_log(live_path)) and dt_follow > 0.5)
    report("f", ok, f"follow() on a 40-line demo scan written in real time (25x faster, {dt_follow:.1f} s) by "
                    f"another thread stops at the end record with the same state as the finished file")

    # (g) to (n) session view ------------------------------------------------------------------------------------
    from copilot.viewer.check_session import check_session

    try:
        check_session(tmp / "session", report)
    except Exception as err:
        import traceback

        traceback.print_exc()
        report("session", False, f"broke off: {err!r}")

    print(f"log: {log_path}")
    print(f"gif: {out_gif}")
    for png in pngs:
        print(f"png: {png}")
    dt = time.perf_counter() - t_all
    if fails:
        print(f"FAILED: {', '.join(fails)} ({dt:.0f} s)")
        return 1
    print(f"({dt:.0f} s)")
    print("all checks passed")
    return 0


def _session(parser, args) -> int:
    if args.log or args.demo:
        parser.error("give a session folder, a log file or --demo, only one of them")
    if args.follow and (args.out or args.stills):
        parser.error("--follow opens a window; leave it out to write files")
    if args.out and Path(args.out).suffix.lower() not in (".mp4", ".gif", ".png", ""):
        parser.error("--out must end in .mp4, .gif or .png, or name a folder")
    if args.agent and not args.follow and not Path(args.agent).is_file():
        parser.error(f"no such transcript: {args.agent}")
    if args.out or args.stills:
        import matplotlib

        matplotlib.use("Agg", force=True)
    from copilot.viewer.session import Playback, read_agent_words
    from copilot.viewer.session_play import export, follow_session, play, stills

    if args.follow:
        _, times = follow_session(args.session, agent=args.agent, interval_s=min(args.interval, 0.1))
        print(f"{times['redraws']} redraws, median {times['median_ms']:.0f} ms, longest {times['max_ms']:.0f} ms")
        return 0
    words = read_agent_words(args.agent) if args.agent else None
    timing = {"speedup": 8.0 if args.speedup is None else args.speedup, "slow": args.slow, "paused_s": args.pause[0],
              "decided_s": args.pause[1]}
    if args.seconds:
        timing = Playback.SHORT | {"seconds": args.seconds}
        for item in args.times:
            name, _, value = item.partition("=")
            try:
                if name not in Playback.SHORT or not 0 <= float(value) <= 60:
                    raise ValueError
            except ValueError:
                parser.error(f"--times takes NAME=SECONDS with 0 to 60 s and a name of {', '.join(Playback.SHORT)}; got {item!r}")
            timing[name] = float(value)
    elif args.times:
        parser.error("--times needs --seconds")
    try:
        if args.stills:
            for path in stills(args.session, args.stills, words=words, style=args.style, **timing):
                print(f"wrote {path}")
        if args.out:
            got = export(args.session, args.out, words=words, fps=args.fps or 30.0, style=args.style, **timing,
                         say=lambda text: print(text, flush=True))
            print(f"wrote {got['path']}: {got['frames']} frames, {got['seconds']:.1f} s, {got['ms_per_frame']:.0f} ms per "
                  f"frame to draw")
        if not args.out and not args.stills:
            play(args.session, words=words, fps=args.fps or 15.0, **timing)
    except (ValueError, FileExistsError, RuntimeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m copilot.viewer", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?", help="scan log (JSON Lines, see copilot.contracts), or a session folder")
    parser.add_argument("--session", metavar="FOLDER", help="session folder; with --follow it may not exist yet")
    parser.add_argument("--agent", metavar="FILE", help="session: transcript of the agent, to show its own words")
    parser.add_argument("--stills", metavar="FOLDER", help="session: write PNG files 1920 x 1080 here")
    parser.add_argument("--slow", type=float, default=4.0, help="session: the 24 lines up to a tip event run this much "
                        "slower (default 4, 1 = off)")
    parser.add_argument("--pause", type=float, nargs=2, default=(4.0, 8.0), metavar=("BEFORE", "WITH"),
                        help="session: seconds a pause is shown before and with the decision (default 4 8)")
    parser.add_argument("--style", choices=("full", "video"), default="full", help="session: video = the scene of the video (no source line, "
                        "agent's decisions in a box, line numbers; users, 2026-12-17)")
    parser.add_argument("--times", nargs="+", default=[], metavar="NAME=S", help="session, with --seconds: seconds of single pages and pauses, e.g. "
                        "setup_s=3 evidence_s=2.5 decided_s=5 report_s=3 truth_s=4 (0 leaves a page out)")
    parser.add_argument("--seconds", type=float, help="session: length of the whole video, with short pauses; the playback speed follows "
                        "from it and is shown (replaces --speedup, --slow and --pause)")
    parser.add_argument("--out", help="write this file instead of opening a window: .png (final frame) or .gif; session also .mp4 or a folder")
    parser.add_argument("--follow", action="store_true", help="follow a log that is still being written")
    parser.add_argument("--demo", action="store_true", help="write a demo log to a temp file and show that")
    parser.add_argument("--selfcheck", action="store_true", help="headless self-check")
    parser.add_argument("--every", type=int, default=8, help="replay: lines per frame (default 8)")
    parser.add_argument("--fps", type=float, help="frames per second (default 10, session 30)")
    parser.add_argument("--interval", type=float, default=0.5, help="follow: seconds between polls (default 0.5)")
    parser.add_argument("--speedup", type=float,
                        help="session: times faster than the instrument (default 8); --demo --follow: times faster than "
                             "its 2 lines/s (default 4)")
    parser.add_argument("--seed", type=int, default=0, help="--demo: seed of the demo scan")
    args = parser.parse_args(argv)

    if args.selfcheck:
        return selfcheck()
    if args.log and Path(args.log).is_dir() and not args.session:
        args.session, args.log = args.log, None
    if args.session:
        return _session(parser, args)
    if args.agent or args.stills:
        parser.error("--agent and --stills need a session folder")
    args.fps = 10.0 if args.fps is None else args.fps
    args.speedup = 4.0 if args.speedup is None else args.speedup
    if args.demo == bool(args.log):
        parser.error("give a log file or --demo (not both)")
    if args.follow and args.out:
        parser.error("--follow opens a window; use --out without --follow for a file")
    if args.out and Path(args.out).suffix.lower() not in (".png", ".gif"):
        parser.error("--out must end in .png or .gif")
    if args.out:
        import matplotlib

        matplotlib.use("Agg", force=True)
    from copilot.viewer.demo_log import write_demo_log
    from copilot.viewer.replay import follow, replay

    path = args.log
    if args.demo:
        path = str(Path(tempfile.mkdtemp(prefix="copilot_viewer_demo_")) / f"demo-{args.seed}.jsonl")
        print(f"demo log: {path}", flush=True)
        if args.follow:
            threading.Thread(target=write_demo_log, args=(path,), daemon=True,
                             kwargs=dict(seed=args.seed, realtime=True, speedup=args.speedup)).start()
        else:
            write_demo_log(path, seed=args.seed)
    elif not args.follow and not Path(path).is_file():
        parser.error(f"no such log file: {path}")
    if args.follow:
        follow(path, interval_s=args.interval)
        return 0
    written = replay(path, out=args.out, every=args.every, fps=args.fps)
    if written is not None:
        print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
