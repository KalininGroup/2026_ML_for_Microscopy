"""One fresh HTTP session. Count every acknowledged image, including recovery frames."""
import math
import time
from urllib.parse import urlsplit


class StopRun(BaseException):
    """Transport and accounting failures must pass through optional-stage guards."""


class EmptyBeam(RuntimeError):
    """An explicit empty-ray rejection, with the server counters still unchanged."""


def endpoint(url):
    p = urlsplit(url)
    if (p.scheme != "http" or not p.hostname or p.username is not None or p.password is not None
            or p.fragment or p.query or p.path not in ("", "/") or not p.port or ":" in p.hostname):
        raise ValueError("Use the assigned http://HOST:PORT URL")
    return p.hostname, p.port


def cost(exposure, binning):
    if not math.isfinite(exposure) or exposure <= 0 or binning not in (1, 2, 4, 8, 16):
        raise ValueError("Invalid camera settings")
    return max(1, math.floor(exposure / 5 + 1e-9)) / math.sqrt(binning)


class Session:
    def __init__(self, client, expected_seed):
        self._client = client
        self._expected_seed = expected_seed
        self.images, self.used = 0, 0.0
        self.limit = 3000.
        self.start = time.monotonic()
        self.end = self.start + 5400.
        self._active = True
        self.on_charge = None
        first = self.confirm()
        if first.get("budget") is not None:
            self.limit = min(self.limit, float(first["budget"]))
        if first.get("time_limit_s") is not None:
            self.end = min(self.end, self.start + float(first["time_limit_s"]))
        if self.limit <= 0 or self.time_left() <= 0:
            self._stop("No budget or time remaining")

    def _stop(self, message):
        self._active = False
        raise StopRun(message)

    def time_left(self):
        return self.end - time.monotonic()

    def _call(self, name, *args, **kwargs):
        if not self._active:
            raise StopRun("Session closed")
        if name != "info" and self.time_left() <= 0.5:
            self._stop("Wall-clock limit reached")
        try:
            return getattr(self._client, name)(*args, **kwargs)
        except Exception as exc:
            # All incident rays outside model support. Only this explicit *uncharged*
            # rejection permits the fixed alternative recovery setting in the image fit.
            if (name == "acquire" and type(exc) is RuntimeError and
                    str(exc) == "ValueError: zero-size array to reduction operation maximum which has no identity"):
                self.confirm()
                raise EmptyBeam("Rejected empty ray field") from exc
            self._stop(f"{name} failed ({type(exc).__name__}), no retry")

    def _verify(self, status):
        if (status.get("level") != "L2" or status.get("seed") != self._expected_seed or
                status.get("acquisitions") != self.images or
                not math.isclose(float(status.get("budget_used", math.nan)), self.used, rel_tol=0, abs_tol=1.1e-6)):
            self._stop("Mismatched session identity, images or charge")

    def confirm(self):
        r = self._call("info")
        self._verify(r)
        return r

    def state(self):
        status = self._call("state")
        self._verify(status)
        return status

    def hidden_parameters(self):
        return self._call("hidden_parameters")

    def nominal(self):
        return self._call("nominal")

    def reset(self):
        return self._call("reset")

    def set_lens(self, name, excitation):
        return self._call("set_lens", name, float(excitation))

    def set_deflector(self, name, x, y):
        return self._call("set_deflector", name, float(x), float(y))

    def set_specimen(self, inserted):
        return self._call("set_specimen", bool(inserted))

    def set_ht_offset(self, volts):
        return self._call("set_ht_offset", float(volts))

    def acquire(self, exposure_s=0.01, binning=8):
        import numpy as np
        delta = cost(exposure_s, binning)
        if self.used + delta > self.limit + 1.e-9:
            self._stop("Charge limit reached")
        r = self._call("acquire", exposure_s=float(exposure_s), binning=int(binning))
        self.images += 1
        self.used += delta
        try:
            if (r["binning"] != binning or r["exposure_s"] != exposure_s or
                    not math.isclose(r["cost"], delta, rel_tol=0., abs_tol=1e-10) or
                    not math.isclose(r["budget_used"], self.used, rel_tol=0., abs_tol=1.1e-6) or
                    not math.isclose(r["pixel_size_m"], 14e-6 * binning, rel_tol=1e-9) or
                    r["image"].shape != (4096 // binning,) * 2 or
                    r["image"].dtype != np.dtype("<u4")):
                self._stop("Invalid acquisition response")
        except Exception as exc:
            self._stop(f"Invalid acquisition response ({type(exc).__name__})")
        if self.on_charge is not None:
            try:
                self.on_charge()
            except Exception as exc:
                self._stop(f"Charge checkpoint failed ({type(exc).__name__})")
        return r
