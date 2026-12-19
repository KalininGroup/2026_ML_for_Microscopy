"""Block `guard`: transparent proxy around the AutoScript client, the only microscope a skill ever sees.
1. trace: every call and every set, with its duration -> events guard -> twin;
2. frames: keeps thumbnails of acquired images for the feedback;
3. guard: refuses the twin console (configuration / get_value): a skill cannot read the ground truth."""
from __future__ import annotations

import time

import numpy as np

from . import bus

_PLAIN = (int, float, str, bool, bytes, type(None), np.ndarray, np.generic, list, tuple, dict, set)
_BLOCKED = ("configuration", "get_value", "set_value")


class GuardError(RuntimeError):
    pass


def _state_value(v):
    v = getattr(v, "nominal", v)                             # magnification objects
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    return repr(v)[:80]


class SeedTimeout(BaseException):
    """The skill passed the factory's per-seed time cap. A BaseException on purpose: a skill's `except Exception`
    must not swallow it. Factory only (the official bench has no cap); the seed counts as a failure."""


class Recorder:
    def __init__(self, keep_images: int = 6, frame_hook=None, cap_s: float | None = None):
        self.events, self.images, self.keep = [], [], keep_images
        self.cap_s = cap_s                                    # per-seed cap on the skill's own time (None: no cap)
        self.t0 = time.time()
        self.state: dict = {}                                 # last value the skill set / passed, per path
        self.frame_hook = frame_hook                          # metrics.FrameLogger.on_frame
        self.overhead = 0.0                                   # factory time inside the skill's run (removed)
        self.n_frames = 0

    def check_cap(self):
        if self.cap_s and time.time() - self.t0 - self.overhead > self.cap_s:
            raise SeedTimeout("stopped by the factory at the %.0f s per-seed cap" % self.cap_s)

    def add(self, kind, path, detail="", dt=0.0):
        self.events.append({"t": round(time.time() - self.t0, 2), "kind": kind, "path": path, "detail": detail,
                            "dt": round(dt, 3)})
        if kind in ("call", "set"):
            bus.emit("guard", "twin", kind, path=path, dt=round(dt, 3))

    def image(self, data, pixel_nm=None):
        a = None if data is None else np.asarray(data)
        if a is None or a.ndim != 2:
            return
        self.n_frames += 1
        if self.frame_hook:
            self.overhead += self.frame_hook(a, pixel_nm, dict(self.state))
        step = max(1, a.shape[0] // 256)
        self.images.append(a[::step, ::step].astype(np.float32))
        if len(self.images) > self.keep:
            del self.images[2]                                  # keep the first two and the latest

    def summary(self) -> dict:
        counts, secs = {}, {}
        for e in self.events:
            counts[e["path"]] = counts.get(e["path"], 0) + 1
            secs[e["path"]] = round(secs.get(e["path"], 0.0) + e["dt"], 2)
        ev = self.events if len(self.events) <= 50 else self.events[:25] + self.events[-25:]
        return {"n_events": len(self.events), "calls": counts, "seconds_by_call": secs, "trace": ev}


def unwrap(v):
    if isinstance(v, Proxy):
        return object.__getattribute__(v, "_obj")
    if isinstance(v, (list, tuple)):
        return type(v)(unwrap(x) for x in v)
    if isinstance(v, dict):
        return {k: unwrap(x) for k, x in v.items()}
    return v


class Proxy:
    __slots__ = ("_obj", "_path", "_rec")

    def __init__(self, obj, path, rec):
        object.__setattr__(self, "_obj", obj)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_rec", rec)

    def __getattr__(self, name):
        path, rec = object.__getattribute__(self, "_path"), object.__getattribute__(self, "_rec")
        if name in _BLOCKED:
            bus.emit("guard", "evaluator", "blocked", path=path + "." + name)
            raise GuardError("forbidden in a skill: %s.%s (twin console / ground truth)" % (path, name))
        t = time.time()
        v = getattr(object.__getattribute__(self, "_obj"), name)
        full = path + "." + name
        if isinstance(v, _PLAIN) and not callable(v):
            rec.add("get", full, repr(v)[:80], time.time() - t)
            return v
        return Proxy(v, full, rec)

    def __setattr__(self, name, value):
        path, rec = object.__getattribute__(self, "_path"), object.__getattribute__(self, "_rec")
        rec.check_cap()
        t = time.time()
        setattr(object.__getattribute__(self, "_obj"), name, unwrap(value))
        rec.add("set", path + "." + name, repr(unwrap(value))[:80], time.time() - t)
        rec.state[path + "." + name] = _state_value(unwrap(value))

    def __call__(self, *args, **kwargs):
        path, rec = object.__getattribute__(self, "_path"), object.__getattribute__(self, "_rec")
        rec.check_cap()
        t = time.time()
        out = object.__getattribute__(self, "_obj")(*unwrap(args), **unwrap(kwargs))
        rec.add("call", path, repr(unwrap(args))[:80] if args else "", time.time() - t)
        if "move" in path and args:
            rec.state[path] = _state_value(unwrap(args[0]))
        if "acquire" in path:
            try:
                px = float(out.metadata.binary_result.pixel_size.x) * 1e9
            except Exception:
                px = None
            rec.image(getattr(out, "data", None), px)
        return out

    def __iter__(self):
        return iter(object.__getattribute__(self, "_obj"))

    def __getitem__(self, k):
        return object.__getattribute__(self, "_obj")[k]

    def __len__(self):
        return len(object.__getattribute__(self, "_obj"))

    def __repr__(self):
        return "Proxy(%s)" % object.__getattribute__(self, "_path")


def wrap(microscope, rec: Recorder):
    return Proxy(microscope, "m", rec)
