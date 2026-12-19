"""Client for the AFM digital twin at smartafm.com (standard library only).

The twin runs on its server; a program starts image runs with raster settings, follows
them and reads back images and metrics. Everything is SI (m, N, Hz, V, s), and setting
names are those of the web page; ``schema()`` lists them with units and limits.

The API key is never passed on the command line or printed. ``load_key()`` reads it from
the ``SMARTAFM_KEY`` environment variable, or else from ``~/.smartafm/key`` (a file the
user creates; it is outside the repository). Every request sends it as a Bearer token.

This client covers what these experiments need (schema, settings, image runs, status, the
settings a run used, metrics, images, stop). The site's own ``afm_client.py`` covers more (line-by-line control,
force curves, sweeps, favorites).
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

DEFAULT_URL = "https://smartafm.com"
KEY_ENV = "SMARTAFM_KEY"
KEY_FILE = Path.home() / ".smartafm" / "key"


class TwinError(RuntimeError):
    """The twin refused a request (HTTP status >= 400) or could not be reached."""


def load_key() -> str:
    key = os.environ.get(KEY_ENV, "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8-sig").strip()   # -sig: Notepad's BOM
    if not key:
        raise TwinError(f"no API key: set {KEY_ENV} or save the key in {KEY_FILE}")
    return key


def _f32(b64: str, shape=None) -> np.ndarray:
    data = np.frombuffer(base64.b64decode(b64), dtype=np.float32) if b64 else np.zeros(0, np.float32)
    return data.reshape(shape) if shape is not None else data


class SmartAFM:
    def __init__(self, url: str = DEFAULT_URL, key: str | None = None, timeout: float = 60.0):
        self.url = url.rstrip("/")
        self._key = load_key() if key is None else key
        self.timeout = timeout

    def __repr__(self):                       # never show the key
        return f"SmartAFM({self.url!r})"

    # ------------------------------------------------------------------ plumbing
    def _call(self, method: str, path: str, body=None, query=None, timeout=None, raw=False):
        """One request; a dropped connection is retried (reads 3 times, writes once
        when the server never answered)."""
        tries = 3 if method == "GET" else 2
        for i in range(tries):
            try:
                return self._call_once(method, path, body, query, timeout, raw)
            except (ConnectionError, TimeoutError) as e:
                if i == tries - 1:
                    raise TwinError(f"connection to {self.url} failed: {e}") from None
                time.sleep(2.0 * (i + 1))

    def _call_once(self, method: str, path: str, body=None, query=None, timeout=None, raw=False):
        url = self.url + path
        if query:
            url += "?" + urllib.parse.urlencode(query)
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("Authorization", f"Bearer {self._key}")
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                payload = response.read()
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf-8", "replace")
            try:
                text = json.loads(text).get("error", text)
            except (ValueError, AttributeError):
                pass
            raise TwinError(f"{e.code}: {text}") from None
        except urllib.error.URLError as e:
            if isinstance(e.reason, (ConnectionError, TimeoutError)):
                raise e.reason from None
            raise TwinError(f"cannot reach {self.url}: {e.reason}") from None
        return payload if raw else json.loads(payload)

    # ----------------------------------------------------------------- settings
    def schema(self) -> dict:
        """Settings with labels, units and limits; image channels; sweepable parameters."""
        return self._call("GET", "/api/me")

    def settings(self) -> dict:
        """The current settings: {'scan', 'params', 'force', 'tune'}."""
        return self._call("GET", "/api/settings")["settings"]

    # --------------------------------------------------------------------- runs
    def start_image(self, scan: dict, params: dict | None = None, hold: bool = False) -> str:
        """Start an image run with these scan settings; returns the run id. A setting
        left out may take the account's saved value (what the web app last set), so
        experiments send full settings (``samples.pin``)."""
        body = {"kind": "image", "hold": hold, "settings": {"scan": scan, "params": params or {}}}
        return self._call("POST", "/api/runs", body)["id"]

    def state(self, run_id: str) -> dict:
        return self._call("GET", f"/api/runs/{run_id}")

    def wait(self, run_id: str, poll: float = 2.0, timeout: float | None = None) -> dict:
        """Poll until the run is no longer queued or running; returns its final state."""
        start = time.monotonic()
        while True:
            state = self.state(run_id)
            if state.get("status") not in ("queued", "running"):
                return state
            if timeout is not None and time.monotonic() - start > timeout:
                raise TwinError(f"run {run_id} still {state.get('status')} after {timeout:.0f} s")
            time.sleep(poll)

    def run_settings(self, run_id: str) -> dict:
        """The settings the server recorded for a run: {'scan', 'params', 'force', 'tune'}."""
        return json.loads(self._call("GET", f"/api/runs/{run_id}/files/settings.json", raw=True))

    def metrics(self, run_id: str) -> dict:
        return self._call("GET", f"/api/runs/{run_id}/metrics")["metrics"]

    def image(self, run_id: str, channel: str = "Height", direction: str = "Trace") -> np.ndarray:
        """[line, point] float array; NaN where not scanned."""
        r = self._call("GET", f"/api/runs/{run_id}/image",
                       query={"channel": channel, "direction": direction})
        return _f32(r["data"], (r["lines"], r["points"])).astype(float)

    def stop(self, run_id: str) -> dict:
        return self._call("POST", f"/api/runs/{run_id}/stop", {})

    def runs(self) -> list:
        return self._call("GET", "/api/runs")["runs"]

    # ------------------------------------------------- line-by-line control (AC)
    def put_settings(self, scan: dict | None = None, params: dict | None = None,
                     force: dict | None = None, tune: dict | None = None) -> dict:
        """Change the account's present settings (tune and force curves use them)."""
        body = {k: v for k, v in dict(scan=scan, params=params, force=force, tune=tune).items() if v}
        return self._call("PUT", "/api/settings", body)

    def lines(self, run_id: str, after: int = 0, channels=None, wait: float = 25,
              follow: bool = True):
        """Yield each scanned line from number ``after`` on, as soon as it exists:
        dict with number, line, setpoint, metrics and data[channel][direction] (numpy)."""
        n = after
        while True:
            r = self._call("GET", f"/api/runs/{run_id}/lines", timeout=wait + 35, query=dict(
                after=n, wait=wait if follow else 0, channels=",".join(channels or []),
                curves="false", points="", curve_step=1))
            for d in r["items"]:
                d["data"] = {c: {dd: np.array([np.nan if v is None else v for v in vals], float)
                                 for dd, vals in dirs.items()} for c, dirs in d["data"].items()}
                n = d["number"] + 1
                yield d
            if not follow or (r["status"] not in ("queued", "running") and n >= r["lines_done"]):
                return

    def run_set(self, run_id: str, scan: dict | None = None, params: dict | None = None) -> dict:
        """Change settings of a running image (at once or from the next line)."""
        return self._call("POST", f"/api/runs/{run_id}/settings",
                          {"scan": scan or {}, "params": params or {}})

    def next(self, run_id: str, scan: dict | None = None, params: dict | None = None) -> dict:
        """Hold mode: apply these settings, then scan the next line."""
        return self._call("POST", f"/api/runs/{run_id}/next",
                          {"scan": scan or {}, "params": params or {}})

    def hold(self, run_id: str, on: bool = True) -> dict:
        return self._call("POST", f"/api/runs/{run_id}/hold", {"hold": on})

    def tune(self, auto: bool = False) -> dict:
        """AC Mode frequency sweep on the account's present settings (auto: also sets
        drive frequency and amplitude). Arrays as numpy."""
        r = self._call("POST", "/api/tune", {"kind": "auto" if auto else "single"}, timeout=180)
        t = r["tune"]
        return dict(frequency=_f32(t["f"]).astype(float), amplitude=_f32(t["amplitude"]).astype(float),
                    phase=_f32(t["phase"]).astype(float), f0=t["f0"], q=t["q"],
                    drive_freq=t["drive_freq"], settings=r["settings"])

    def start_force(self, force: dict, params: dict | None = None) -> str:
        """Start a force curve (force: mode 'AC Mode' | 'Contact', force_dist, velocity,
        trig_ratio, ...); returns the run id."""
        body = {"kind": "force", "settings": {"force": force, "params": params or {}}}
        return self._call("POST", "/api/runs", body)["id"]

    def force_curve(self, run_id: str) -> dict:
        """A finished force-curve run's columns as numpy arrays."""
        r = self._call("GET", f"/api/runs/{run_id}/curve")
        return {k: _f32(v).astype(float) for k, v in r["data"].items()}

    def force_law(self, tip_radius: float = 0.0) -> list:
        r = self._call("GET", "/api/forcelaw", query={"radius": tip_radius})
        return [dict(m, gap=_f32(m["gap"]), approach=_f32(m["approach"]),
                     retract=_f32(m["retract"])) for m in r["materials"]]
