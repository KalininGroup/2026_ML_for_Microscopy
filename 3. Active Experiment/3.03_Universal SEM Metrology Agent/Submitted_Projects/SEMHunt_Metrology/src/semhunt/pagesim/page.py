"""Drive a local copy of the organizers' public standalone simulator page, headless.

What this is. The organizers serve a standalone simulator (one HTML file, Virtual SEM by Diogo
Aguiam and Joana Santos, INL) at the root of the competition site and say that it "is for
practice". Their guide says that the page makes no network requests, and that the challenge
server itself runs "engine pages". The file carries a machine API (``window.semApi``) and an
engine mode (``?engine``) with a virtual clock. This module loads a copy of that file from the
local disk in a headless browser and exposes it through the same ``Instrument`` surface as the
server, so the alignment, focus, survey and measurement routines can be exercised offline on
the same optics model that the server uses.

What this is not. It is not the organizers' server: no HTTP layer, no budgets enforced by them,
no scoring service, and above all none of their challenge definitions. Which specimen, which
seed, which options, which hidden misalignments, which defect size and which start state a
real task uses is known only to the server. The task set-ups in ``semhunt.pagesim.tasks`` are
guesses built from the public task table.

Rules. Nothing here contacts the competition server. The page is not redistributed with
semhunt (its header reserves the authors' rights until their public release): the user saves
it once from the site root and passes its path (``SEMHUNT_PAGE`` or ``--page``). The only
network access is the page's own pinned Three.js import from the jsDelivr CDN.

Needs the optional dependency ``playwright`` and a Chromium or Chrome browser.
"""
from __future__ import annotations

import time
import base64
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .. import physics as ph

PAGE_ENV = "SEMHUNT_PAGE"


class PageSimError(RuntimeError):
    pass


def find_page(path: str | os.PathLike | None = None) -> Path:
    p = path or os.environ.get(PAGE_ENV)
    if not p:
        raise PageSimError(
            f"no simulator page given: save the standalone simulator from the competition site root to a local "
            f"file and set {PAGE_ENV}=/path/to/index.html (or pass --page). semhunt does not ship that file.")
    p = Path(p).expanduser()
    if not p.is_file():
        raise PageSimError(f"simulator page not found: {p}")
    return p


class PageSim:
    """One engine-mode instance of the public simulator page.

    Args:
        page: path of the locally saved page (default: ``$SEMHUNT_PAGE``).
        headless: run the browser without a window.
        channel: Playwright browser channel; ``"chrome"`` uses an installed Google Chrome, ``None``
            the Chromium that Playwright installed.
    """

    def __init__(self, page: str | os.PathLike | None = None, headless: bool = True, channel: str | None = "chrome"):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as e:      # pragma: no cover
            raise PageSimError("the public-simulator backend needs playwright: pip install 'semhunt[pagesim]'") from e
        self.path = find_page(page)
        self._pw = sync_playwright().start()
        # SEMHUNT_ANGLE picks the browser's graphics back end (metal, swiftshader, gl, ...): renders can differ a
        # little between back ends, and the competition server's engine does not run on this machine's GPU
        angle = os.environ.get("SEMHUNT_ANGLE", "")
        args = ["--ignore-gpu-blocklist", "--enable-webgl",
                (f"--use-angle={angle}" if angle else "--use-angle=metal" if os.uname().sysname == "Darwin" else "--use-gl=angle")]
        if angle == "swiftshader":
            args.append("--enable-unsafe-swiftshader")
        last = None
        self._browser = None
        for attempt in range(3):
            # A launch can fail once for no lasting reason (four workers starting a browser at the same moment on a
            # loaded machine: a 2048-run rehearsal died on it at its first step). Each browser is tried, then all
            # of them again after a pause.
            for ch in ([channel] if channel else []) + [None]:
                try:
                    self._browser = self._pw.chromium.launch(headless=headless, args=args, **({"channel": ch} if ch else {}))
                    break
                except Exception as e:     # try the next browser
                    last = e
            if self._browser is not None:
                break
            time.sleep(2.0 * (attempt + 1))
        if self._browser is None:
            self._pw.stop()
            raise PageSimError(f"could not start a browser: {last}")
        self._page = self._browser.new_page()
        self.console: list[str] = []
        self._page.on("pageerror", lambda e: self.console.append("pageerror: " + str(e)[:300]))
        self._page.goto(self.path.as_uri() + "?engine")
        self._page.wait_for_function("() => !!window.semApi && semApi.mode === 'engine'", timeout=60000)
        self.frame = np.zeros((ph.IMG_H, ph.IMG_W), np.uint16)
        self.version = self.js("() => semApi.about().version")
        self.gpu = self.js("() => semApi.gpu()")
        self.js("() => semApi.stream(true)")
        self.chal: dict[str, Any] | None = None
        self.restore_each = os.environ.get("SEMHUNT_RESTORE", "") == "1"
        self.t_start = 0.0
        self.actions = 0
        self.attempts = 0
        self.verdicts: list[dict] = []

    # ---- plumbing --------------------------------------------------------------------------------------

    def js(self, expr: str, arg: Any = None) -> Any:
        return self._page.evaluate(expr, arg)

    def close(self) -> None:
        try:
            self._browser.close()
        finally:
            self._pw.stop()

    def __enter__(self) -> "PageSim":
        return self

    def __exit__(self, *a: Any) -> None:
        self.close()

    def _drain(self) -> int:
        out = self.js("() => semApi.lines()")
        n = 0
        for c in out.get("chunks", []):
            step = int(c.get("step", 1))
            px = np.frombuffer(base64.b64decode(c["pixels"]), "<u2")
            rows, width = int(c["rows"]), int(c["width"])
            if c.get("bits", 16) == 8:
                px = px.astype(np.uint16)
            px = px.reshape(rows // step, width // step)
            if step > 1:
                px = np.repeat(np.repeat(px, step, 0), step, 1)
            r0, c0 = int(c["row0"]), int(c["col0"])
            self.frame[r0:r0 + rows, c0:c0 + width] = px[:ph.IMG_H - r0, :ph.IMG_W - c0]
            n += 1
        return n

    # ---- engine-only set-up (what the server does behind its API) ------------------------------------------

    def configure(self, cfg: dict) -> dict:
        """Set up a specimen, flaws, hidden misalignments, start state and locks (engine ``configure``)."""
        r = self.js("(cfg) => semApi.configure(cfg)", cfg)
        if not r.get("ok"):
            raise PageSimError(f"configure refused: {r}")
        self.js("() => semApi.stream(true)")
        self.frame[:] = 0
        self.wait(0.5)                       # the server lets 0.5 s pass before the run clock starts
        self.t_start = float(self.js("() => performance.now() / 1000"))
        self.actions = self.attempts = 0
        self.verdicts = []
        return r

    def metrics(self) -> dict:
        """Ground truth of the local page (the server never forward this). For local practice only."""
        return self.js("() => semApi.metrics()")

    # ---- Instrument protocol ---------------------------------------------------------------------------------

    def schema(self) -> dict:
        return self.js("() => semApi.schema()")

    def get(self) -> dict:
        return self.js("() => semApi.get()")

    def _roundtrip(self) -> None:
        """SEMHUNT_RESTORE=1: put the session through the engine's own snapshot and restore before a call, the way a
        server that parks sessions between requests would. An experiment switch; off by default."""
        if self.restore_each:
            r = self.js("() => { const sn = semApi.snapshot(); return sn && sn.ok === false ? sn : semApi.restore(sn); }")
            if not (r or {}).get("ok"):
                raise PageSimError(f"snapshot / restore refused: {r}")
            self.js("() => semApi.stream(true)")

    def set(self, **values: Any) -> dict:
        self.actions += 1
        self._roundtrip()
        return self.js("(v) => semApi.set(v)", values)

    def act(self, name: str) -> dict:
        self.actions += 1
        r = self.js("(n) => semApi.act(n)", name)
        if not r.get("ok"):
            raise PageSimError(f"422 {r.get('error')}")
        return r

    def run_block(self) -> dict:
        t = float(self.js("() => performance.now() / 1000"))
        return {"time_used": t - self.t_start, "wall_used": None, "sim_used": t - self.t_start, "timing": "simulated",
                "actions_used": self.actions, "attempts_used": self.attempts}

    def wait(self, seconds: float) -> dict:
        self._roundtrip()
        r = self.js("(s) => semApi.step(s)", float(seconds))
        if not r.get("ok"):
            raise PageSimError(f"step refused: {r}")
        self._drain()
        st = self.state()
        return {"ok": True, "t": r["t"], "frames": r["frames"], **st}

    def readouts(self) -> dict:
        return self.js("() => semApi.readouts()")

    def state(self) -> dict:
        st = self.js("() => ({readouts: semApi.readouts(), controls: semApi.get()})")
        st["run"] = self.run_block()
        return st

    def image(self) -> np.ndarray:
        return self.frame.copy()

    def submit(self, **answer: float) -> dict:
        """Judge an answer the way the documentation describes, from the page's own ground truth."""
        self.actions += 1
        self.attempts += 1
        if not self.chal:
            raise PageSimError("no task configured")
        v = judge(self.chal, self.metrics(), answer)
        t = self.run_block()["time_used"]
        v["t"] = t
        v["score_default"] = (round(1000.0 * v["q"] * math.exp(-t / 300.0), 2) if v["correct"] else 0.0)
        v["score"] = v["score_default"]
        v["attempts_left"] = None
        v["status"] = "solved" if v["correct"] else "open"
        self.verdicts.append(v)
        return v


def judge(chal: dict, m: dict, answer: dict) -> dict:
    """Local stand-in for the server's verdict.

    locate: distance between the submitted stage position and the stage position that centers the
    target (specimen point (x, z) is centered at stage (-x, -z) with the stage untilted and unrotated),
    plus the page's own in-view, size and sharpness test of the target at submission.
    measure: relative error against the page's generated truth.
    """
    kind, tol = chal["answer"], chal["tolerance"]
    if kind == "locate":
        d = next(x for x in m["defects"] if x["id"] == chal["defect_id"])
        tx, ty = -d["at"][0] * 1e-6, -d["at"][2] * 1e-6
        err = math.hypot(float(answer["x"]) - tx, float(answer["y"]) - ty)
        reason = ("not at the target" if err > tol else "target not in the field of view" if not d["inView"]
                  else "target too small in the image" if not d["big"] else "target not sharp" if not d["sharp"] else "correct")
        return {"correct": reason == "correct", "reason": reason, "q": max(0.0, 1 - 0.5 * err / tol), "error": err,
                "truth": {"x": tx, "y": ty}, "inView": d["inView"], "big": d["big"], "sharp": d["sharp"]}
    truth = float(m["truth"][chal["truth_key"]])
    rel = abs(float(answer["value"]) - truth) / truth
    ok = rel <= tol
    return {"correct": ok, "reason": "correct" if ok else "value out of tolerance", "q": max(0.0, 1 - 0.5 * rel / tol),
            "error": rel, "truth": {"value": truth}}
