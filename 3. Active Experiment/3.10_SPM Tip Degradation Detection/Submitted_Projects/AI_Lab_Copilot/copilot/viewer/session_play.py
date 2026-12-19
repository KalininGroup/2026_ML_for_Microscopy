"""Show a session folder: window, video, stills, live.

    export(folder, "session.mp4", words=read_agent_words("agent.jsonl"))    # or .gif, .png, or a folder for PNGs
    stills(folder, "slides")                                                # PNG files
    play(folder)                                                            # window
    follow_session(folder)                                                  # window beside a running scan

MP4 needs ffmpeg: the environment variable FFMPEG, the PATH, or the conda env, in this order. Without it `export`
writes the frames as PNG files and a small GIF, and prints the command that turns the PNG files into the MP4.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from copilot.viewer.session import (AgentWords, Moment, Playback, Session, holds, read_agent_words, scan_state)
from copilot.viewer.session_figure import H, W, SessionFigure, height_limits

__all__ = ["export", "stills", "play", "follow_session", "find_ffmpeg", "count_frames", "hold_note", "STILLS"]

STILLS = ("1_before", "2_paused", "3_decided", "4_after", "5_end")
_GIF_FPS, _GIF_SIZE = 10, (960, 540)


def find_ffmpeg() -> str | None:
    for found in (os.environ.get("FFMPEG"), shutil.which("ffmpeg"),
                  shutil.which("ffmpeg", path=str(Path(sys.prefix) / "Library" / "bin")),
                  shutil.which("ffmpeg", path=str(Path(sys.prefix) / "bin"))):
        if found and Path(found).is_file():
            return found
    return None


def hold_note(moment: Moment, words: AgentWords | None = None) -> str:
    """What the video says about the length of a pause: the log has no time for its end. With a transcript the
    time to the answer is shown beside the decision instead."""
    if moment.phase not in ("paused", "decided"):
        return ""
    return f"Pause shown for {moment.phase_s:g} s" + ("" if words is not None else "; the log does not give its real length")


def _frame(pic: SessionFigure, session: Session, m: Moment, *, still: bool = True) -> np.ndarray:
    """still: the tip at rest; else on its way to the newest estimate at the time of the frame."""
    return pic.draw(session, scan=m.scan, phase=m.phase, speed=m.speed, note=hold_note(m, pic.words), t=None if still else m.t_video,
                    front=m.front)


PAGE_FADE_S, PANEL_FADE_S, TRIALS_S = 0.17, 0.1, 1.6        # from page to page, within a page, the trial scans one after the other
_IMAGES = (slice(140, 745), slice(36, 1250))               # rows and columns of the two scan images: they move on during a fade
_TIP = (slice(146, 446), slice(1290, 1880))                # the tip moves by itself
_CLOCK = (slice(25, 75), slice(600, 1340))


def _frames(playback: Playback, pic: SessionFigure, fps: float):
    """(moment, RGBA frame), with soft changes from page to page and within a page."""
    old = shown = mark = None
    k = many = 0
    for m, image, now in _raw_frames(playback, pic, fps):
        if mark is not None and now != mark:
            old, k = shown, 0
            many = int(round((PAGE_FADE_S if now[:2] != mark[:2] else PANEL_FADE_S) * fps))
            within = now[:2] == mark[:2] and now[0] == "scan"
            whole = now[:3] != mark[:3]                   # else only words and numbers changed: the scan images stay sharp
        mark, k = now, k + 1
        if old is not None and k <= many:
            a = k / (many + 1)
            mixed = (old * np.float32(1 - a) + image * np.float32(a) + 0.5).astype(np.uint8)
            if not whole:
                mixed[_IMAGES] = image[_IMAGES]
            if within:
                for part in (_TIP, _CLOCK):
                    mixed[part] = image[part]
            image = mixed
        else:
            old = None
        shown = image
        yield m, image


def _raw_frames(playback: Playback, pic: SessionFigure, fps: float):
    """(moment, frame, mark): the mark is (page, scan, what is drawn over the scan images, number of the layout)."""
    last, image, shift, pages = None, None, 0.0, extra_pages(playback)
    n = int(round(playback.setup_s * fps)) if "setup" in pages else 0
    if n:
        from copilot.mcp.tuning import read_runs
        trials, seen = max(len(r["tried"]) for r in read_runs(playback.folder)), {}
        for k in range(n):
            upto = 1 + int(k / (TRIALS_S * fps) * trials)
            if upto <= trials and k / fps < playback.setup_s - 2.0:
                if upto not in seen:
                    seen = {upto: extra_pages(playback, upto)["setup"]}
                yield Moment(k / fps, 0, "setup", None, playback.setup_s), seen[upto], ("setup", 0, 0, 0)
            else:
                yield Moment(k / fps, 0, "setup", None, playback.setup_s), pages["setup"], ("setup", 0, 1, 0)
        shift = n / fps
    for m in playback.moments(fps):
        m = replace(m, t_video=m.t_video + shift)
        view = playback.session.views[m.scan]
        now = (m.scan, m.phase, m.speed, view.lines_done, m.front, len(view.commands))
        if now != last or image is None or pic.moving:
            image, last = _frame(pic, playback.session, m, still=False).copy(), now
        over = (m.phase, len(view.events), sum(r.kind in ("suggest", "rescan_result") for r in view.commands))
        yield m, image, ("compare" if m.phase == "compare" else "scan", m.scan, over, pic.redraws)
    t = m.t_video
    for name, page, seconds in (("report", pages.get("report"), playback.report_s), ("truth", truth_page(playback), playback.truth_s)):
        for _ in range(int(round(seconds * fps)) if page is not None else 0):
            t += 1 / fps
            yield Moment(t, 0, name, None, seconds), page, (name, 0, 0, 0)


def extra_pages(playback: Playback, upto: int | None = None) -> dict[str, np.ndarray]:
    """"setup" (the tuning before the scan) and "report" (the agent's report), as far as the session has them."""
    from copilot.viewer.session_pages import report_frame, setup_frame

    made = {"setup": setup_frame(playback.full, playback.folder, upto)}
    if upto is None:
        made["report"] = report_frame(playback.full, playback.folder)
    return {name: np.asarray(page.fig.canvas.buffer_rgba()) for name, page in made.items() if page is not None}


def truth_page(playback: Playback) -> np.ndarray | None:
    """The page "check against the truth" of the first scan, if a truth file lies beside its log (simulation only)."""
    from copilot.viewer.session_figure import truth_frame
    from copilot.viewer.tip_compare import read_truth

    truth = read_truth(playback.folder / "truth_000.json")
    if truth is None:
        return None
    return np.asarray(truth_frame(playback.full, truth, limits=height_limits(playback.full)).fig.canvas.buffer_rgba())


def _video_args(fps: float) -> list[str]:
    return ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium",
            "-crf", "18", "-threads", "4", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", "-r", f"{fps:g}"]


def _save_png(path: Path, image: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(image[..., :3]).save(path)


def export(folder, out, *, words: AgentWords | None = None, fps: float = 30.0, ffmpeg: str | None = "auto",
           say=lambda text: None, style: str = "full", **timing) -> dict:
    """Write the session as `out`: .mp4, .gif, .png (last frame), or a folder name for a PNG sequence. `timing`:
    the options of `Playback`. Returns {"path", "frames", "seconds", "ms_per_frame", "redraws"}."""
    out = Path(out)
    playback = Playback(folder, **timing)
    pic = SessionFigure(limits=height_limits(playback.full), words=words, style=style)
    kind = out.suffix.lower()
    if kind not in (".mp4", ".gif", ".png", ""):
        raise ValueError("out must end in .mp4, .gif or .png, or name a folder")
    if kind == ".png":
        for m in playback.moments(5):
            pass
        _save_png(out, _frame(pic, playback.session, m))
        return {"path": out, "frames": 1, "seconds": 0.0, "ms_per_frame": 0.0, "redraws": pic.redraws}
    if ffmpeg == "auto":
        ffmpeg = find_ffmpeg()
    sequence = gif = proc = None
    if kind == ".mp4" and ffmpeg:
        proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
                                 "-r", f"{fps:g}", "-i", "-", "-an", *_video_args(fps), str(out)],
                                stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    elif kind == ".gif":
        gif = out
    else:
        sequence = out if kind == "" else out.with_name(out.stem + "_frames")
        sequence.mkdir(parents=True, exist_ok=True)
        if any(sequence.glob("frame_*.png")):
            raise FileExistsError(f"{sequence} already holds frames: use a new folder")
        gif = out.with_suffix(".gif") if kind else None
    small: list = []
    n, t0 = 0, time.perf_counter()
    spent = 0.0
    try:
        t = time.perf_counter()
        for m, image in _frames(playback, pic, fps):
            spent += time.perf_counter() - t
            if proc is not None:
                proc.stdin.write(image.tobytes())
            if sequence is not None:
                _save_png(sequence / f"frame_{n:05d}.png", image)
            if gif is not None and int(m.t_video * _GIF_FPS + 1e-6) >= len(small):
                from PIL import Image
                small.append(Image.fromarray(image[..., :3]).resize(_GIF_SIZE, Image.LANCZOS).quantize(128))
            n += 1
            if n % 300 == 0:
                say(f"{n} frames, {time.perf_counter() - t0:.0f} s")
            t = time.perf_counter()
    except OSError as err:                                # ffmpeg went away: its message says why
        if proc is None:
            raise
        raise RuntimeError(f"ffmpeg stopped: {err}; {proc.stderr.read().decode(errors='replace').strip()}") from err
    finally:
        if proc is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            message = proc.stderr.read().decode(errors="replace").strip()
            proc.wait()
    if proc is not None and proc.returncode:
        raise RuntimeError(f"ffmpeg failed: {message}")
    if gif is not None:
        small[0].save(gif, save_all=True, append_images=small[1:], duration=round(1000 / _GIF_FPS), loop=0)
    path = out
    if sequence is not None:
        path = sequence
        command = " ".join(["ffmpeg", "-framerate", f"{fps:g}", "-i", f'"{sequence / "frame_%05d.png"}"',
                            *(f'"{a}"' if "=" in a else a for a in _video_args(fps)), f'"{sequence.with_suffix(".mp4")}"'])
        say(("No ffmpeg found. " if kind else "") + f"PNG frames: {sequence}. To make the MP4:\n{command}")
    return {"path": path, "frames": n, "seconds": n / fps, "ms_per_frame": 1000 * spent / max(n, 1), "redraws": pic.redraws}


def count_frames(path, ffmpeg: str | None = None) -> tuple[int, tuple[int, int]]:
    """(frames, (width, height)) of a video or GIF, by decoding it."""
    if Path(path).suffix.lower() == ".gif":
        from PIL import Image
        with Image.open(path) as gif:
            return gif.n_frames, gif.size
    ffmpeg = ffmpeg or find_ffmpeg()
    tiny = subprocess.run([ffmpeg, "-loglevel", "error", "-i", str(path), "-vf", "scale=32:18,format=gray", "-fps_mode",
                           "passthrough", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    one = subprocess.run([ffmpeg, "-loglevel", "error", "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-c:v",
                          "png", "-"], capture_output=True, check=True).stdout
    size = (int.from_bytes(one[16:20], "big"), int.from_bytes(one[20:24], "big"))
    return len(tiny) // (32 * 18), size


def stills(folder, out, *, words: AgentWords | None = None, style: str = "full", **timing) -> list[Path]:
    """Five PNG files 1920 x 1080 (`STILLS`), and `0_setup.png`, `6_report.png`, `7_truth.png` if the session has the tuning, the report, a truth file: shortly before the first event, paused, decided, well after it, end (the
    comparison if there are two scans). Without a pause: five moments spread over the session."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    playback = Playback(folder, **timing)
    seen = list(playback.moments(10))
    paused = [k for k, m in enumerate(seen) if m.phase == "paused"]
    decided = [k for k, m in enumerate(seen) if m.phase == "decided"]
    if paused and decided:
        first_end = next(k for k in decided if k + 1 == len(seen) or seen[k + 1].phase != "decided")
        later = [k for k, m in enumerate(seen) if k > first_end and m.phase == "scan"] or [len(seen) - 1]
        fast = [k for k in range(paused[0]) if seen[k].speed == playback.speedup] or [max(paused[0] - 1, 0)]
        picks = [fast[-1], paused[0], decided[0], later[int(0.7 * (len(later) - 1))], len(seen) - 1]
    else:
        picks = [int(f * (len(seen) - 1)) for f in (0.2, 0.4, 0.6, 0.8, 1.0)]
    pic = SessionFigure(limits=height_limits(playback.full), words=words, style=style)
    paths = []
    for k, m in enumerate(playback.moments(10)):
        for name in (name for name, pick in zip(STILLS, picks) if pick == k):
            paths.append(out / f"{name}.png")
            _save_png(paths[-1], _frame(pic, playback.session, m))
    page = truth_page(playback)
    if page is not None:
        paths.append(out / "7_truth.png")
        _save_png(paths[-1], page)
    for name, image in extra_pages(playback).items():
        paths.append(out / {"setup": "0_setup.png", "report": "6_report.png"}[name])
        _save_png(paths[-1], image)
    return paths


# ----------------------------------------------------------------------------------------------------------
# windows
# ----------------------------------------------------------------------------------------------------------
class _Window:
    """pyplot window that shows what a `SessionFigure` draws. With a backend without windows (Agg) it only draws."""

    def __init__(self, width_px: int = 1440, **kw):
        import matplotlib
        import matplotlib.pyplot as plt

        self.plt = plt
        self.real = matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template", "pgf")
        dpi = width_px / (W / 100)
        with matplotlib.rc_context({"toolbar": "None"}):
            self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=dpi)
        self.pic = SessionFigure(fig=self.fig, **kw)
        self.pic.body.fine = 1
        self.ms: list[float] = []                         # time per redraw
        if self.real:
            self.fig.canvas.manager.set_window_title("Scan co-pilot")
            self.fig.show()
            self.fig.canvas.flush_events()

    @property
    def open(self) -> bool:
        return not self.real or self.plt.fignum_exists(self.fig.number)

    def show(self, session: Session, **kw) -> None:
        if not self.open:
            return
        t = time.perf_counter()
        self.pic.draw(session, **kw)
        if self.real:
            self.fig.canvas.blit(self.fig.bbox)
            self.fig.canvas.flush_events()
        self.ms.append(1000 * (time.perf_counter() - t))

    def wait(self, seconds: float) -> None:
        if not self.real:
            time.sleep(max(seconds, 0))
        elif self.open:
            self.fig.canvas.start_event_loop(max(seconds, 0.001))

    def stay(self, session: Session, **kw) -> None:
        """Keep the last picture until the window is closed, also after a resize."""
        while self.real and self.open:
            if self.pic.stale:
                self.show(session, **kw)
            self.wait(0.1)
        self.plt.close(self.fig)


def play(folder, *, words: AgentWords | None = None, fps: float = 15.0, **timing) -> None:
    """Play in a window, in video time: frames are skipped if the PC is too slow."""
    playback = Playback(folder, **timing)
    window = _Window(limits=height_limits(playback.full), words=words)
    t0 = time.perf_counter()
    for m in playback.moments(fps):
        late = time.perf_counter() - t0 - m.t_video
        if late < 2 / fps or m.phase != "scan":
            window.show(playback.session, scan=m.scan, phase=m.phase, speed=m.speed, note=hold_note(m, words), t=m.t_video, front=m.front)
            window.wait(t0 + m.t_video - time.perf_counter())
        if not window.open:
            return
    window.stay(playback.session, scan=m.scan, phase=m.phase)


def _live_note(session: Session) -> str:
    view = session.views[-1]
    if scan_state(view) != "paused":
        return ""
    args = holds(view)[-1]["hold"].args
    left = args.get("until_unix", 0) - time.time()
    return f"Without an answer in {left:.0f} s: {args.get('default', 'continue')}" if left > 0 else ""


def follow_session(folder, *, agent=None, interval_s: float = 0.1, timeout_s: float | None = None, compare_after_s: float = 6.0,
                   width_px: int = 1440) -> tuple[Session, dict]:
    """Window beside a running scan: the same layout, always the newest state. The folder may not exist yet. After
    the last scan the comparison is shown (two scans or more); the window stays until it is closed. agent: transcript
    that may still be growing. Ends early after `timeout_s` without news. Returns the session and redraw times."""
    session, window = Session(), _Window(width_px)
    last_news, ended, note, size = time.monotonic(), None, "", -1
    phase = "live"
    while window.open:
        news = session.follow(folder)
        if agent is not None and Path(agent).is_file() and Path(agent).stat().st_size != size:
            size = Path(agent).stat().st_size
            window.pic.words, news = read_agent_words(agent), news + 1
        now = _live_note(session) if session.views else ""
        if news or now != note or window.pic.stale or window.pic.moving:
            note = now
            window.show(session, phase=phase, note=note, t=time.monotonic())
        if news:
            last_news = time.monotonic()
        end = session.views[-1].end if session.views else None
        if end is not None and end.reason != "tip_exchange":
            ended = ended or time.monotonic()
            if time.monotonic() - ended >= (compare_after_s if len(session.views) > 1 else 0.0):
                phase = "compare" if len(session.views) > 1 else "end"
                window.show(session, phase=phase)
                break
        if timeout_s is not None and time.monotonic() - last_news > timeout_s:
            break
        window.wait(interval_s)
    window.stay(session, phase=phase)
    ms = np.array(window.ms or [np.nan])
    return session, {"redraws": len(window.ms), "median_ms": float(np.median(ms)), "max_ms": float(ms.max()),
                     "rebuilds": window.pic.redraws}
