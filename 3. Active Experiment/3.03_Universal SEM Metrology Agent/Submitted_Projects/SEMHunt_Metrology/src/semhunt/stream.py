"""Frames from the documented scan-line stream (``WS /v1/sessions/{sid}/stream``) instead of ``GET .../image``.

Why: the server's clock counts the client's round trips. A frame through ``image`` is a megabyte of PNG fetched
after the scan (0.6 to 0.7 s on Dec 15); the stream delivers the same lines while they are scanned, during the
``wait`` whose rendering time the server does not count. One call less for every frame.

The stream is a convenience, never a dependency: when it is not connected, late or incomplete, ``frame_since``
returns None and the caller fetches the image as before.
"""
from __future__ import annotations

import collections
import json
import struct
import threading
import time

import numpy as np

H, W = 768, 1024


def parse(msg: bytes):
    """(header, rows) of one binary stream message, or None if it is not one."""
    if not isinstance(msg, (bytes, bytearray)) or msg[:4] != b"SEM1":
        return None
    (n,) = struct.unpack("<I", msg[4:8])
    header = json.loads(msg[8:8 + n])
    step = int(header.get("step", 1))
    dt = np.uint8 if int(header.get("depth", header.get("bits", 16))) == 8 else np.dtype("<u2")
    rows = np.frombuffer(msg, dt, offset=8 + n).reshape(header["rows"] // step, header["width"] // step)
    return header, rows


MARK_KEY = "brightness"     # the control whose value marks which write a scanned row has seen (instrument.Tracked.overlap)


class FrameStream:
    """Keeps the latest value and the scan time of every row of a 1024 x 768 frame."""

    def __init__(self):
        self.frame = np.zeros((H, W), np.uint16)
        self.row_t = np.full(H, -1.0)          # instrument clock [s] at which each row was last scanned
        self.t_last = -1.0                     # instrument clock of the newest chunk
        self.plain = True                      # False once a chunk came that a plain 1024 x 768 frame cannot hold
        self.n_msgs = 0
        self.marks: collections.deque = collections.deque(maxlen=20000)   # (instrument clock, MARK_KEY in force) of every chunk
        self.error: str | None = None
        self.connected = threading.Event()
        self._cv = threading.Condition()
        self._ws = None
        self._stop = False
        self._thread: threading.Thread | None = None

    # ---- feeding ---------------------------------------------------------------------------------------------

    def feed(self, msg: bytes) -> None:
        try:
            p = parse(msg)
        except Exception:                      # a message this reader does not understand: leave frames to image()
            with self._cv:
                self.plain = False
                self._cv.notify_all()
            return
        if p is None:
            return
        h, rows = p
        with self._cv:
            self.n_msgs += 1
            try:                               # the settings the rows were scanned with (see Tracked.overlap)
                self.marks.append((float(h["t"]), float((h.get("settings") or {}).get(MARK_KEY))))
            except (TypeError, ValueError, KeyError):
                self.marks.append((float(h.get("t", -1.0)), None))
            r0, c0, nr, nc = int(h["row0"]), int(h["col0"]), int(h["rows"]), int(h["width"])
            if "fw" in h or "fh" in h or int(h.get("step", 1)) != 1 or rows.dtype != np.dtype("<u2") \
                    or c0 != 0 or nc != W or r0 + nr > H:
                self.plain = False             # larger frame, lower resolution or reduced area: left to image()
            else:
                self.frame[r0:r0 + nr] = rows
                self.row_t[r0:r0 + nr] = float(h["t"])
            self.t_last = max(self.t_last, float(h["t"]))
            self._cv.notify_all()

    def start(self, url: str, sid: str, key: str) -> "FrameStream":
        """Connect in a background thread (the handshake must not hold the run up)."""
        self._thread = threading.Thread(target=self._run, args=(url, sid, key), daemon=True)
        self._thread.start()
        return self

    def _run(self, url: str, sid: str, key: str) -> None:
        try:
            from websockets.sync.client import connect
            ws_url = url.replace("http", "ws", 1) + f"/v1/sessions/{sid}/stream"
            try:
                ws = connect(ws_url, max_size=8 * 2 ** 20, open_timeout=10, proxy=None)
            except TypeError:                  # an older websockets without the proxy argument
                ws = connect(ws_url, max_size=8 * 2 ** 20, open_timeout=10)
            self._ws = ws
            ws.send(json.dumps({"key": key}))
            self.connected.set()
            for msg in ws:
                if self._stop:
                    break
                self.feed(msg)
        except Exception as e:                 # the caller falls back to image()
            self.error = f"{type(e).__name__}: {str(e)[:120]}"
        finally:
            self.connected.clear()
            with self._cv:
                self._cv.notify_all()

    # ---- reading ---------------------------------------------------------------------------------------------

    def frame_since(self, t_after: float, t_end: float, timeout: float = 0.6) -> np.ndarray | None:
        """A copy of the frame once every row has been scanned after instrument time ``t_after`` and the stream
        has reached ``t_end`` (the clock after the wait); None if that does not happen within ``timeout``."""
        if not self.connected.is_set() or not self.plain:
            return None
        ok = lambda: self.t_last >= t_end - 0.06 and bool((self.row_t > t_after + 1e-9).all())   # noqa: E731
        with self._cv:
            if not self._cv.wait_for(lambda: ok() or not self.connected.is_set() or not self.plain, timeout):
                return None
            return self.frame.copy() if (ok() and self.plain) else None

    def marks_between(self, t_after: float, t_end: float, timeout: float = 0.6) -> list | None:
        """The MARK_KEY value in force for every chunk scanned after instrument time ``t_after`` up to ``t_end``,
        once the stream has reached ``t_end``; None if it does not within ``timeout`` (or is not connected)."""
        if not self.connected.is_set():
            return None
        with self._cv:
            if not self._cv.wait_for(lambda: self.t_last >= t_end - 0.06 or not self.connected.is_set(), timeout):
                return None
            if self.t_last < t_end - 0.06:
                return None
            return [m for t, m in self.marks if t_after + 1e-9 < t <= t_end + 1e-6]

    def close(self) -> None:
        self._stop = True
        try:
            if self._ws is not None:
                self._ws.close()
        except Exception:
            pass
