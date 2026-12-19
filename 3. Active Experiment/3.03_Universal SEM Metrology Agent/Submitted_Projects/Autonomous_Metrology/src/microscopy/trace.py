"""One event log for everything: instrument calls, solver decisions, agent turns, human approvals.

The dashboard reads ONLY this. One JSON object per line in runs/<run_id>/trace.jsonl:

    {"v": 1, "run_id": "20261215-101500-um-asic-pad", "seq": 12, "ts": 1765790100.12, "t": 3.41,
     "module": "align", "action": "autofocus_step", "params": {"focus": 0.01165, "score": 0.031},
     "image": "frames/00007.png", "dose_C": 9.9e-12, "confidence": null, "why": "coarse sweep 4/9",
     "ledger": {"requests": 31, "writes": 9, "images": 7, "touch_alarms": 0, "elapsed_s": 3.41}}

Fields
    v           schema version (bump if you change the shape; the dashboard checks it)
    run_id      one id per pipeline run
    seq         0, 1, 2, ... within the run
    ts / t      unix time / seconds since the run started
    module      instrument | align | locate | measure | orchestrator | agent | harness | human
    action      what happened: set, act, acquire, submit, error, TOUCH_ALARM, stage, decision, llm_call,
                tool_call, approval, ... (free text, keep it short and stable)
    params      JSON-able details (controls set, answer, scores ...)
    image       path of an 8-bit PNG relative to the run dir, or null
    dose_C      cumulative dose estimate so far
    confidence  0..1 when the event carries a judgement, else null
    why         one human-readable line: what and why (shown to judges)
    ledger      requests / writes / images / touch_alarms / elapsed_s at this moment

Usage
    from microscopy import trace
    with trace.run("runs/my-run", run_id="my-run"):   # writes runs/my-run/trace.jsonl + frames/
        ...                                            # Instrument calls are traced automatically
        trace.emit("align", "autofocus_done", params={"focus": f}, confidence=0.4, why="max tenengrad")
Without `trace.run`, events go to an in-memory MemoryTracer (tests can inspect `trace.get().events`).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
MODULES = ("instrument", "align", "locate", "measure", "orchestrator", "agent", "harness", "human")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return f"<array {x.shape} {x.dtype}>"
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return f if math.isfinite(f) else str(f)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    return str(x)


class MemoryTracer:
    """Keeps events in memory. Base class for FileTracer."""

    def __init__(self, run_id: str = "memory"):
        self.run_id = run_id
        self.t0 = time.monotonic()
        self.seq = 0
        self.events: list[dict] = []
        self.dose_C = 0.0

    def _save_image(self, img: np.ndarray) -> str | None:
        return None

    def emit(self, module: str, action: str, params: dict | None = None, image: np.ndarray | None = None,
             confidence: float | None = None, why: str = "", ledger: dict | None = None,
             dose_C: float | None = None) -> dict:
        if dose_C is not None:
            self.dose_C = float(dose_C)
        ev = {
            "v": SCHEMA_VERSION, "run_id": self.run_id, "seq": self.seq, "ts": time.time(),
            "t": round(time.monotonic() - self.t0, 4), "module": module, "action": action,
            "params": _jsonable(params or {}), "image": self._save_image(image) if image is not None else None,
            "dose_C": self.dose_C, "confidence": None if confidence is None else float(confidence),
            "why": why, "ledger": _jsonable(ledger or {}),
        }
        self.seq += 1
        self.events.append(ev)
        self._write(ev)
        return ev

    def _write(self, ev: dict) -> None:
        pass

    def close(self) -> None:
        pass


class FileTracer(MemoryTracer):
    """Appends to <run_dir>/trace.jsonl and saves frames as 8-bit PNGs in <run_dir>/frames/."""

    def __init__(self, run_dir: str | Path, run_id: str | None = None, save_images: bool = True,
                 image_max_px: int = 512):
        run_dir = Path(run_dir)
        super().__init__(run_id or run_dir.name)
        self.run_dir = run_dir
        self.save_images = save_images
        self.image_max_px = image_max_px
        (run_dir / "frames").mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "trace.jsonl"
        self._f = self.path.open("a")
        self._n_img = 0
        # Frames are encoded and written on one background thread: PNG encoding took ~12 ms per frame (+37 ms with
        # MICROSCOPY_RAW_FRAMES) on the run's own thread, and the run's wall clock counts. close() waits for them.
        self._saver = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trace-frames")

    def _save_image(self, img: np.ndarray) -> str | None:
        if not self.save_images:
            return None
        name = f"frames/{self._n_img:05d}.png"
        self._saver.submit(self._write_frame, np.array(img, copy=True), self._n_img, name)  # copy: caller may edit it
        self._n_img += 1
        return name

    def _write_frame(self, img: np.ndarray, n: int, name: str) -> None:
        from PIL import Image

        from microscopy.imaging.preprocess import view8

        try:
            tmp = self.run_dir / f"{name}.part"  # rename when done: the live dashboard never sees half a PNG
            Image.fromarray(view8(img, self.image_max_px)).save(tmp, format="PNG")
            os.replace(tmp, self.run_dir / name)
            if os.environ.get("MICROSCOPY_RAW_FRAMES") == "1":  # full-res 16-bit copy, e.g. for training data
                raw = self.run_dir / "frames_raw"
                raw.mkdir(exist_ok=True)
                Image.fromarray(np.ascontiguousarray(img).astype(np.uint16)).save(raw / f"{n:05d}.png")
        except Exception as e:  # noqa: BLE001 - a lost frame must never stop the run
            print(f"trace: could not save {name}: {type(e).__name__}: {e}")

    def flush_frames(self) -> None:
        """Wait until every frame emitted so far is on disk."""
        self._saver.submit(lambda: None).result()

    def _write(self, ev: dict) -> None:
        self._f.write(json.dumps(ev) + "\n")
        self._f.flush()  # the live dashboard tails this file

    def close(self) -> None:
        self._saver.shutdown(wait=True)
        self._f.close()


_current: MemoryTracer = MemoryTracer()


def get() -> MemoryTracer:
    return _current


def set_current(tracer: MemoryTracer) -> MemoryTracer:
    global _current
    prev, _current = _current, tracer
    return prev


@contextlib.contextmanager
def run(run_dir: str | Path, run_id: str | None = None, save_images: bool = True) -> Iterator[FileTracer]:
    """Trace everything inside the block to run_dir/trace.jsonl."""
    tracer = FileTracer(run_dir, run_id, save_images)
    prev = set_current(tracer)
    try:
        yield tracer
    finally:
        set_current(prev)
        tracer.close()


def emit(module: str, action: str, params: dict | None = None, image: np.ndarray | None = None,
         confidence: float | None = None, why: str = "", ledger: dict | None = None) -> dict:
    """Log one event to the current tracer (solvers call this)."""
    return _current.emit(module, action, params, image, confidence, why, ledger)


def result(module: str, res, action: str = "result") -> dict:
    """Log a solver Result (answer, confidence, why)."""
    return emit(module, action, params={"answer": res.answer}, confidence=res.confidence, why=res.why)


def load(path: str | Path) -> list[dict]:
    """Read a trace.jsonl (skips a half-written last line)."""
    out = []
    for line in Path(path).read_text().splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            out.append(json.loads(line))
    return out
