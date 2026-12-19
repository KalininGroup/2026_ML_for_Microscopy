"""Run trace: every frame, read-out, action and decision of a run, in one folder.

Layout of a run folder::

    run.json            task, mode, limits, timing, outcome, budget summary
    trace.jsonl         one JSON object per event, in order (calls, read-outs, decisions, frames)
    frames/0001.png     every frame exactly as received (16-bit PNG)
    frames/0001.json    the controls and read-outs that the frame was taken with

The API key is never written: no event carries headers, and ``scrub`` drops any field whose name
looks like a credential before it reaches the disk.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

_SECRET_WORDS = ("key", "token", "secret", "password", "authorization", "invite", "team_code")


def scrub(obj: Any) -> Any:
    """Copy ``obj`` into plain JSON types, dropping credential-like fields."""
    if isinstance(obj, dict):
        return {str(k): scrub(v) for k, v in obj.items()
                if not any(w in str(k).lower() for w in _SECRET_WORDS) or str(k) in ("key_controls",)}
    if isinstance(obj, (list, tuple)):
        return [scrub(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist() if obj.size <= 64 else f"<array {obj.shape} {obj.dtype}>"
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


class Trace:
    """Writes a run folder. With ``folder=None`` it keeps the events in memory only (tests)."""

    def __init__(self, folder: str | Path | None = None, save_frames: bool = True, echo: bool = False):
        self.folder = Path(folder) if folder else None
        self.save_frames, self.echo = save_frames, echo
        self.events: list[dict] = []
        self.n_frames = 0
        self.t0 = time.time()
        self._fh = None
        self._q = self._writer = None
        if self.folder:
            (self.folder / "frames").mkdir(parents=True, exist_ok=True)
            self._fh = open(self.folder / "trace.jsonl", "a", encoding="utf-8")
            if self.save_frames:
                # frames are written by a second thread: the run's clock counts the client's own time between calls
                import queue
                import threading
                self._q = queue.Queue()
                self._writer = threading.Thread(target=self._write_frames, daemon=True)
                self._writer.start()
                import atexit
                atexit.register(self.close)                      # a script that forgets close() still gets its frames

    def _write_frames(self) -> None:
        from PIL import Image
        while True:
            item = self._q.get()
            if item is None:
                return
            name, img, meta = item
            try:
                Image.fromarray(np.asarray(img, dtype=np.uint16)).save(self.folder / "frames" / f"{name}.png", compress_level=1)
                with open(self.folder / "frames" / f"{name}.json", "w", encoding="utf-8") as fh:
                    json.dump(scrub(meta), fh)
            except Exception:                                   # a frame that cannot be saved must not stop a run
                pass

    def _emit(self, ev: dict) -> None:
        ev = scrub({"seq": len(self.events), "t": round(time.time() - self.t0, 4), **ev})
        self.events.append(ev)
        if self._fh:
            self._fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
            self._fh.flush()

    def call(self, **ev: Any) -> None:
        self._emit({"type": "call", **ev})

    def readouts(self, ro: dict, **extra: Any) -> None:
        self._emit({"type": "readouts", "readouts": ro, **{k: v for k, v in extra.items() if v is not None}})

    def decision(self, stage: str, message: str, **data: Any) -> None:
        self._emit({"type": "decision", "stage": stage, "message": message, "data": data})
        if self.echo:
            tail = "  " + json.dumps(scrub(data), ensure_ascii=False) if data else ""
            print(f"[{stage}] {message}{tail[:400]}", flush=True)

    def frame(self, img: np.ndarray, **meta: Any) -> None:
        self.n_frames += 1
        name = f"{self.n_frames:04d}"
        sub = img[::4, ::4] if img.size > 100_000 else img       # percentiles of every 16th pixel: a millisecond
        p01, p50, p99 = (float(v) for v in np.percentile(sub, (1, 50, 99)))
        ev = {"type": "frame", "frame": name, "shape": list(img.shape), "p01": p01, "p50": p50, "p99": p99,
              "stage": meta.get("stage"), "why": meta.get("why")}
        self._emit(ev)
        if self._q is not None:
            self._q.put((name, img, {"controls": dict(meta.get("controls") or {}), "readouts": dict(meta.get("readouts") or {}),
                                     "stage": meta.get("stage"), "why": meta.get("why")}))

    def write_run(self, info: dict) -> None:
        if self.folder:
            with open(self.folder / "run.json", "w", encoding="utf-8") as fh:
                json.dump(scrub(info), fh, indent=2, ensure_ascii=False)

    def decisions(self, stage: str | None = None) -> list[dict]:
        return [e for e in self.events if e["type"] == "decision" and (stage is None or e["stage"] == stage)]

    def close(self) -> None:
        if self._q is not None:
            self._q.put(None)
            self._writer.join(timeout=60)
            self._q = None
        if self._fh:
            self._fh.close()
            self._fh = None
