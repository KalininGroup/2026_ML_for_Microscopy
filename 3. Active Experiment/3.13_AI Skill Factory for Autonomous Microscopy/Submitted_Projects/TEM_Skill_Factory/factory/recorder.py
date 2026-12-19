"""Recorder: a see-through wrapper around the microscope that writes down what a program does to it, for the viewer.

It sits between the program under test (an experiment or a skill) and the microscope, and records, in order:
  - every setting the program changes (`m.optics.intensity = 0.3`, a magnification, the focus ...),
  - every call (stage moves, picture taking ...), with its arguments and duration,
  - every picture: the image itself (saved, at most 512 px) and the microscope state at that moment
    (magnification, focus, intensity, stage position, pixel size).
It changes nothing: every call goes through unchanged, nothing is blocked. Factory side only: the delivered skill
is the same file with or without it. Reading a value is not recorded (only counted).

Idea and design taken from the teammates' factory_workflow/skillfactory/guard.py (Proxy + Recorder), simplified,
without their blocking and event bus, and with full pictures and state snapshots saved to disk.

Use (in a runner):
    rec = Recorder(folder)                 # folder for this run and seed, e.g. _attempts/frames/<run>_seed525
    out = mod.run(wrap(m, rec), **params)  # the program sees the wrapped microscope
    rec.save(extra={...})                  # writes folder/timeline.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

_PLAIN = (int, float, str, bool, bytes, type(None), np.ndarray, np.generic, list, tuple, dict, set)
MAX_PX = 512                       # pictures are saved at most this size (binned), to keep the files small


def _short(v, n=90):
    v = getattr(v, "nominal", v)   # magnification objects
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(_short(x, 40) for x in v) + ")"
    if hasattr(v, "x") and hasattr(v, "y") and not isinstance(v, np.ndarray):   # Point, StagePosition
        parts = []
        for k in ("x", "y", "z", "a", "b"):
            val = getattr(v, k, None)
            if isinstance(val, (int, float)):
                parts.append(f"{k}={val * 1e9:.0f} nm" if k in "xyz" and abs(val) < 1e-2 else f"{k}={val:.4g}")
        return " ".join(parts)[:n]
    return repr(v)[:n]


def unwrap(v):
    if isinstance(v, Proxy):
        return object.__getattribute__(v, "_obj")
    if isinstance(v, (list, tuple)):
        return type(v)(unwrap(x) for x in v)
    if isinstance(v, dict):
        return {k: unwrap(x) for k, x in v.items()}
    return v


class Recorder:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        for old in list(self.folder.glob("frame_*.*")) + list(self.folder.glob("timeline.json")):
            old.unlink()              # a rerun of the same program and seed replaces the old record
        self.t0 = time.time()
        self.events: list[dict] = []
        self.n_gets = 0
        self.n_frames = 0
        self.overhead = 0.0           # seconds spent by the recorder itself (state reads, saving pictures)
        self.microscope = None        # the real microscope, for state snapshots

    def add(self, kind, path, detail="", dt=0.0, **more):
        e = {"t": round(time.time() - self.t0, 2), "kind": kind, "path": path, "detail": detail, "dt": round(dt, 3)}
        e.update(more)
        self.events.append(e)

    def snapshot(self) -> dict:
        """The microscope state now, read from the real microscope (not through the wrapper)."""
        m, s = self.microscope, {}
        if m is None:
            return s
        reads = {"magnification": lambda: m.optics.magnification.value.nominal,
                 "defocus_um": lambda: float(m.optics.focusing.tem.defocus) * 1e6,
                 "intensity": lambda: float(m.optics.intensity),
                 "stage_nm": lambda: [round(float(getattr(m.specimen.stage.position, k) or 0) * 1e9, 1) for k in "xyz"],
                 "beam_shift_nm": lambda: [round(float(m.optics.deflectors.beam_shift.x) * 1e9, 1),
                                           round(float(m.optics.deflectors.beam_shift.y) * 1e9, 1)]}
        for k, f in reads.items():
            try:
                s[k] = f()
            except Exception as ex:
                s[k] = f"n/a ({type(ex).__name__})"
        return s

    def picture(self, out, args, kwargs, dt):
        t = time.time()
        try:
            a = np.asarray(out.data, dtype=np.float32)
            if a.ndim != 2:
                return
            try:
                px = float(out.metadata.binary_result.pixel_size.x) * 1e9
            except Exception:
                px = None
            step = max(1, int(np.ceil(a.shape[0] / MAX_PX)))
            small = a[:a.shape[0] // step * step, :a.shape[1] // step * step]
            small = small.reshape(small.shape[0] // step, step, small.shape[1] // step, step).mean(axis=(1, 3))
            self.n_frames += 1
            name = f"frame_{self.n_frames:03d}.npz"
            np.savez_compressed(self.folder / name, image=small.astype(np.float32))
            noise = float(np.median(np.abs(np.diff(a, axis=1))) * 1.4826 / np.sqrt(2))   # pixel-to-pixel noise
            self.add("picture", "acquire_camera_image", _short(unwrap(args)), dt, frame=name,
                     size_px=int(a.shape[0]), saved_px=int(small.shape[0]), pixel_nm=px,
                     saved_pixel_nm=(px * step if px else None),
                     mean=round(float(a.mean()), 2), std=round(float(a.std()), 2), noise=round(noise, 2),
                     exposure_s=(args[2] if len(args) > 2 else kwargs.get("exposure_time")),
                     state=self.snapshot())
        except Exception as ex:
            self.add("note", "recorder", f"picture not saved: {ex!r}"[:200])
        finally:
            self.overhead += time.time() - t

    def save(self, extra: dict | None = None):
        doc = {"events": self.events, "n_frames": self.n_frames, "n_gets": self.n_gets,
               "recorder_overhead_s": round(self.overhead, 2), **(extra or {})}
        (self.folder / "timeline.json").write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")


class Proxy:
    __slots__ = ("_obj", "_path", "_rec")

    def __init__(self, obj, path, rec):
        object.__setattr__(self, "_obj", obj)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_rec", rec)

    def __getattr__(self, name):
        rec = object.__getattribute__(self, "_rec")
        v = getattr(object.__getattribute__(self, "_obj"), name)
        rec.n_gets += 1
        if isinstance(v, _PLAIN) and not callable(v):
            return v
        return Proxy(v, object.__getattribute__(self, "_path") + "." + name, rec)

    def __setattr__(self, name, value):
        rec = object.__getattribute__(self, "_rec")
        t = time.time()
        setattr(object.__getattribute__(self, "_obj"), name, unwrap(value))
        rec.add("set", object.__getattribute__(self, "_path") + "." + name, _short(unwrap(value)), time.time() - t)

    def __call__(self, *args, **kwargs):
        rec, path = object.__getattribute__(self, "_rec"), object.__getattribute__(self, "_path")
        t = time.time()
        out = object.__getattribute__(self, "_obj")(*unwrap(args), **unwrap(kwargs))
        dt = time.time() - t
        if path.endswith("acquire_camera_image"):
            rec.picture(out, args, kwargs, dt)
        else:
            rec.add("call", path, _short(unwrap(args)) if args else _short(unwrap(kwargs)) if kwargs else "", dt)
        return out

    def __iter__(self):
        return iter(object.__getattribute__(self, "_obj"))

    def __getitem__(self, k):
        return object.__getattribute__(self, "_obj")[k]

    def __len__(self):
        return len(object.__getattribute__(self, "_obj"))

    def __float__(self):
        return float(object.__getattribute__(self, "_obj"))

    def __bool__(self):
        return bool(object.__getattribute__(self, "_obj"))

    def __eq__(self, other):
        return object.__getattribute__(self, "_obj") == unwrap(other)

    def __hash__(self):
        return hash(object.__getattribute__(self, "_obj"))

    def __repr__(self):
        return repr(object.__getattribute__(self, "_obj"))


def wrap(microscope, rec: Recorder):
    rec.microscope = microscope
    return Proxy(microscope, "m", rec)


# ---------------------------------------------------------------- pictures as PNG (for the viewer and for Claude)
def png_bytes(img8: np.ndarray) -> bytes:
    """A grey 8-bit PNG, standard library only (zlib)."""
    import struct
    import zlib
    h, w = img8.shape
    raw = b"".join(b"\x00" + img8[i].tobytes() for i in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def frame_png(npz) -> bytes:
    """A saved picture (frame_NNN.npz) as PNG, contrast stretched between its 1st and 99th percentile."""
    a = np.load(npz)["image"].astype(float)
    lo, hi = np.percentile(a, [1, 99])
    return png_bytes((np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8))


def describe(e: dict) -> str:
    """One line about a recorded picture: how it was taken and what the microscope was set to."""
    s = e.get("state") or {}
    mag = s.get("magnification")
    df, it, st = s.get("defocus_um"), s.get("intensity"), s.get("stage_nm")
    px, spx = e.get("pixel_nm"), e.get("saved_pixel_nm")
    parts = [f"{e.get('size_px')} px, exposure {e.get('exposure_s')} s",
             f"magnification {mag / 1000:g} kx" if isinstance(mag, (int, float)) else f"magnification {mag}",
             f"focus knob {df:+.3f} µm" if isinstance(df, (int, float)) else f"focus {df}",
             f"intensity {it:.3f}" if isinstance(it, (int, float)) else f"intensity {it}",
             f"stage x {st[0]:.0f} nm, y {st[1]:.0f} nm" if isinstance(st, list) else f"stage {st}",
             (f"pixel {px:.2f} nm" + (f" (shown binned to {e.get('saved_px')} px = {spx:.2f} nm/px)"
                                      if spx and abs(spx - px) > 1e-6 else "")) if px else "",
             f"raw mean {e.get('mean')}, noise {e.get('noise')}"]
    return ", ".join(p for p in parts if p)
