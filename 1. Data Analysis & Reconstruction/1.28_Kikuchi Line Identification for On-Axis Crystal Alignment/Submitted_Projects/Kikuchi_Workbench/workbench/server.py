"""Local web server of the Kikuchi Workbench. Binds to 127.0.0.1 only; uploads stay in memory.

Requests are accepted only with a Host header naming this server (against DNS rebinding), and
POST requests only from the page itself (Origin header plus a custom header, which a foreign
page cannot send without a CORS preflight that this server never grants). The header carries the
digest of the program files with which the page was loaded, so a page of another version is refused.
Based on zone_axis_finder/server.py of the project.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import secrets
import threading
import urllib.parse
import urllib.request
import webbrowser
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tornado.httpserver
import tornado.netutil
import tornado.web

from . import PACKAGE, ROOT, __version__, analysis, compare, decode, stage
from .bandmodel import library
from .calibration import CAL, MAX_SCALE
from .crystal import NUMBER, Crystal, gaas
from .optics import VOLTAGE_V

PORT = 8770
PROGRAM = "kikuchi-workbench"
CLIENT_HEADER = "X-Kikuchi-Workbench"
KINDS = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".cif": "text/plain", ".tif": "image/tiff"}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "form-action 'none'; base-uri 'none'; frame-ancestors 'none'")
MAX_FRAMES = 4  # measured frames kept in memory for the comparison
MAX_ATOMS, MAX_LENGTH = 2400, 25.0  # atoms and edge (angstrom) of a cell; the page refuses larger ones first
log = logging.getLogger("workbench")


def _served() -> dict:
    """Every file that can be requested: URL path -> file. Nothing else is ever read."""
    static = {"/" + f.relative_to(ROOT / "static").as_posix(): f for f in (ROOT / "static").rglob("*") if f.suffix in KINDS}
    examples = {"/examples/" + f.name: f for f in (ROOT / "examples").glob("*") if f.suffix in KINDS}
    return {"/": ROOT / "static" / "index.html", **static, **examples}


FILES = _served()


def fingerprint() -> str:
    """Digest of the code, the page and the trained weights as they are on the disk: it changes whenever one of them changes."""
    digest = hashlib.sha256()
    parts = [*PACKAGE.glob("*.py"), *(f for f in (ROOT / "static").rglob("*") if f.suffix in KINDS), *(f for f in (ROOT / "models").glob("*") if f.is_file())]
    for f in sorted(parts):
        digest.update(f.relative_to(ROOT).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


LOADED = fingerprint()  # the files as this process loaded them


def plain(value):
    """JSON default for numpy values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


# --- Reading requests: every value is checked, errors become a message for the page --------------------


def _number(value, name: str, low: float, high: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.") from None
    if not math.isfinite(out) or not low <= out <= high:
        raise ValueError(f"{name} must lie between {low:g} and {high:g}.")
    return out


def _numbers(values, count: int, name: str, low: float, high: float) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError(f"{name} must be a list of {count} numbers.")
    return tuple(_number(v, name, low, high) for v in values)


def read_options(get) -> tuple[int, tuple[float, float] | None]:
    """Beta sign and current stage tilts."""
    if str(get("beta_sign", 1)) not in ("1", "-1"):
        raise ValueError("beta_sign must be 1 or -1.")
    sign = int(get("beta_sign", 1))
    alpha, beta = get("alpha", None), get("beta", None)
    if alpha in (None, "") and beta in (None, ""):
        return sign, None
    try:
        return sign, (_number(alpha, "Tilt", -80, 80), _number(beta, "Tilt", -80, 80))
    except ValueError:
        raise ValueError("Enter both current tilts as numbers between -80 and 80 degrees, or leave both empty.") from None


def read_crystal(data) -> Crystal:
    if not isinstance(data, dict):
        raise ValueError("No crystal structure was sent.")
    cell = _numbers(data.get("cell"), 6, "Cell parameter", 1, 170)
    lengths, angles = _numbers(cell[:3], 3, "Cell length", 1, MAX_LENGTH), _numbers(cell[3:], 3, "Cell angle", 10, 170)
    atoms = data.get("atoms")
    if not isinstance(atoms, list) or not 1 <= len(atoms) <= MAX_ATOMS:
        raise ValueError(f"The structure must have 1 to {MAX_ATOMS} atoms.")
    out = []
    for atom in atoms:
        if not isinstance(atom, dict) or atom.get("element") not in NUMBER:
            raise ValueError("An atom has no valid element.")
        out.append((_numbers(atom.get("frac"), 3, "Atom position", -2, 2), atom["element"], _number(atom.get("occupancy"), "Occupancy", 1e-6, 1)))
    shifts = data.get("translations", [])
    if not isinstance(shifts, list) or len(shifts) > MAX_ATOMS:
        raise ValueError("Invalid centring vectors.")
    crystal = Crystal(str(data.get("name", ""))[:200], (*lengths, *angles), tuple(out), tuple(_numbers(t, 3, "Centring vector", -1, 1) for t in shifts))
    if crystal.volume < 1:
        raise ValueError("The cell is too small.")
    return crystal


def read_placement(data) -> compare.Placement:
    if not isinstance(data, dict):
        raise ValueError("No placement was sent.")
    uvw = data.get("uvw")
    if not isinstance(uvw, list) or len(uvw) != 3 or not all(isinstance(i, int) and abs(i) <= 20 for i in uvw) or not any(uvw):
        raise ValueError("The zone axis [u v w] must be three integers between -20 and 20, not all zero.")
    return compare.Placement(tuple(uvw), _numbers(data.get("pole"), 2, "Zone-axis position", -300, 812), _number(data.get("rotation"), "Rotation", -360, 360),
                             _number(data.get("scale", 1), "Scale", 0.8, 1.25), 1e3 * _number(data.get("kV"), "Voltage", 60, 1000))


# --- Handlers ------------------------------------------------------------------------------------------


class Base(tornado.web.RequestHandler):
    def initialize(self, state):
        self.state = state

    def set_default_headers(self):
        self.set_header("Content-Security-Policy", CSP)
        self.set_header("X-Content-Type-Options", "nosniff")
        self.set_header("X-Frame-Options", "DENY")
        self.set_header("Referrer-Policy", "no-referrer")
        self.set_header("Cache-Control", "no-store")

    def prepare(self):
        port = self.state["port"]
        if self.request.host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            raise tornado.web.HTTPError(403, reason="Unexpected Host header")
        if self.request.method == "POST":
            origin, client = self.request.headers.get("Origin"), self.request.headers.get(CLIENT_HEADER)
            if origin not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}") or client is None:
                raise tornado.web.HTTPError(403, reason="Requests are accepted only from the page of this server")
            if client != LOADED:  # the page sends the digest it was loaded with: a tab left open over an update has another one
                raise tornado.web.HTTPError(409, reason="This page was loaded from another version of the program. Reload the page.")

    def write_error(self, status_code, **kwargs):
        self.send({"error": self._reason if status_code < 500 else "Internal error; see the window in which the program runs."}, status_code)

    def send(self, payload, status=200):
        self.set_status(status)
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.finish(json.dumps(payload, default=plain))

    async def work(self, job, failure: str):
        """Run a job on a worker thread and send its result."""
        try:
            payload = await asyncio.get_running_loop().run_in_executor(self.state["pool"], job)
        except (decode.UploadError, ValueError) as error:
            return self.send({"error": str(error)}, 400)
        except Exception:
            log.exception("%s failed", self.request.path)
            return self.send({"error": failure}, 500)
        self.send(payload)

    def body(self) -> dict:
        data = json.loads(self.request.body or b"{}")
        if not isinstance(data, dict):
            raise ValueError("Invalid request.")
        return data

    def pattern(self, data: dict) -> analysis.Pattern:
        pattern = self.state["frames"].get(data.get("frame"))
        if pattern is None:
            raise ValueError("The measured pattern is no longer in memory. Load the image again.")
        self.state["frames"].move_to_end(data["frame"])
        return pattern

    def file_name(self) -> str:
        return urllib.parse.unquote(self.request.headers.get("X-File-Name", ""))[:300]


class Page(Base):
    def get(self):
        file = FILES.get(urllib.parse.unquote(self.request.path))
        if file is None:
            raise tornado.web.HTTPError(404, reason="Not found")
        kind = KINDS[file.suffix]
        self.set_header("Content-Type", kind + ("; charset=utf-8" if kind.startswith("text/") else ""))
        self.finish(file.read_bytes())


class Hello(Base):
    def get(self):
        """Who answers here, and the calibration and limits that the page needs.
        `unchanged` is false if a program file changed after the start: the page is read from the disk, the code is not."""
        p = CAL.pattern
        self.send(dict(program=PROGRAM, version=__version__, files=LOADED, unchanged=fingerprint() == LOADED, kV=VOLTAGE_V / 1e3,
                       calibration=dict(rotation=p.rotation, detector_rotation=CAL.detector_rotation, e1=p.e1, e2=p.e2, max_scale=MAX_SCALE),
                       limits=dict(strong=compare.STRONG, match_r=compare.MATCH_R, match_offset=compare.MATCH_OFFSET)))


class Preview(Base):
    async def post(self):
        """The decoded frame as a picture, before any detection. Carries no position and no tilt."""
        name, data = self.file_name(), self.request.body

        def job():
            frame = decode.decode(name, data)
            return dict(file=name, input=dict(kind=frame.kind, true_counts=frame.true_counts), preview=analysis.log_view(frame.counts))
        await self.work(job, "This file could not be shown.")


class Analyse(Base):
    async def post(self):
        name, data = self.file_name(), self.request.body
        frames = self.state["frames"]

        def job():
            sign, current = read_options(lambda k, d: self.get_query_argument(k, d))
            pattern = analysis.Pattern(name, decode.decode(name, data))
            result = analysis.analyse(pattern, sign, current)
            result["frame"] = secrets.token_hex(8)
            frames[result["frame"]] = pattern
            while len(frames) > MAX_FRAMES:
                frames.popitem(last=False)
            return result
        await self.work(job, "The analysis failed on this image, so no zone axis is given.")


class Crosscheck(Base):
    async def post(self):
        await self.work(lambda: analysis.crosscheck(self.pattern(self.body())), "The other two methods failed on this image.")


class Geometry(Base):
    async def post(self):
        """Tilts and directions again, for another beta sign or current tilt. No image needed."""
        def job():
            data = self.body()
            sign, current = read_options(data.get)
            centre, pole = _numbers(data.get("centre"), 2, "Beam position", 0, 511), _numbers(data.get("pole"), 2, "Zone-axis position", 0, 511)
            return stage.report(centre, pole, _number(data.get("pattern_rotation"), "Rotation", -360, 360), sign, current)
        await self.work(job, "The tilts could not be calculated.")


class Theory(Base):
    async def post(self):
        """Calculated pattern without a measurement, on the same detector."""
        def job():
            data = self.body()
            place = read_placement(data.get("place"))
            return compare.theory_only(read_crystal(data.get("crystal")), place, _numbers(data.get("centre"), 2, "Beam position", 0, 511))
        await self.work(job, "The pattern could not be calculated for this structure.")


class Compare(Base):
    async def post(self):
        """Theory against measurement: as placed, or after finding the rotation or fitting the placement."""
        def job():
            data = self.body()
            sign, current = read_options(data.get)
            pattern, crystal, place = self.pattern(data), read_crystal(data.get("crystal")), read_placement(data.get("place"))
            free = data.get("fit")
            if free is not None and (not isinstance(free, list) or not set(free) <= {"rotation", "scale"}):
                raise ValueError("Only the rotation and the scale can be fitted besides the position.")
            return compare.run(pattern, crystal, place, search=data.get("find_rotation") is True, free=free, beta_sign=sign, current=current)
        await self.work(job, "The comparison failed for this structure.")


class Axes(Base):
    async def post(self):
        """Which zone axis of this crystal fits the measured pattern best?"""
        def job():
            data = self.body()
            return compare.rank_axes(self.pattern(data), read_crystal(data.get("crystal")), read_placement(data.get("place")))
        await self.work(job, "The zone axes could not be tested for this structure.")


def make_app(state: dict) -> tornado.web.Application:
    routes = {"hello": Hello, "preview": Preview, "analyse": Analyse, "crosscheck": Crosscheck, "geometry": Geometry, "theory": Theory, "compare": Compare, "axes": Axes}
    return tornado.web.Application([(f"/api/{name}", handler, dict(state=state)) for name, handler in routes.items()] + [(r"/.*", Page, dict(state=state))],
                                   serve_traceback=False, compress_response=True)


class Server:
    """The server on its own thread and event loop (used by the tests and by main)."""

    def __init__(self, port: int = 0):
        sockets = tornado.netutil.bind_sockets(port, "127.0.0.1")
        self.port = sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}/"
        self.state = dict(port=self.port, pool=ThreadPoolExecutor(2), frames=OrderedDict())
        ready = threading.Event()

        def run():
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            self.http = tornado.httpserver.HTTPServer(make_app(self.state), max_body_size=decode.MAX_BYTES + 2**20)
            self.http.add_sockets(sockets)
            ready.set()
            self.loop.run_forever()
            self.loop.close()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        ready.wait(10)

    def stop(self):
        async def finish():
            self.http.stop()
            try:
                await asyncio.wait_for(self.http.close_all_connections(), 3)  # so that an open page notices at once
            finally:
                self.loop.stop()
        asyncio.run_coroutine_threadsafe(finish(), self.loop)
        self.thread.join(10)
        self.state["pool"].shutdown(wait=False, cancel_futures=True)


def running(port: int) -> dict | None:
    """What this program answers on the port if it already runs there, otherwise None."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy
        with opener.open(f"http://127.0.0.1:{port}/api/hello", timeout=2) as answer:
            hello = json.loads(answer.read())
            return hello if isinstance(hello, dict) and hello.get("program") == PROGRAM else None
    except (OSError, ValueError):
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m workbench", description="Kikuchi Workbench: measured FluCam pattern against a CIF.")
    parser.add_argument("--port", type=int, default=PORT, help=f"port on 127.0.0.1 (default {PORT}; another free port is used if it is taken)")
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("tornado.access").setLevel(logging.WARNING)
    other = running(args.port) if args.port else None
    if other:
        url = f"http://127.0.0.1:{args.port}/"
        if other.get("files") != fingerprint():  # e.g. started before an update: new page, but numbers from the old code
            print(f"Another copy of Kikuchi Workbench is already running ({url}), and its program files differ from the ones here.\n"
                  "Close its window, then start the program again.")
            raise SystemExit(1)
        print(f"Kikuchi Workbench is already running: {url}")
        if args.open:
            webbrowser.open(url)
        return
    try:
        server = Server(args.port)
    except OSError:
        server = Server(0)
        print(f"Port {args.port} is in use by another program; using {server.port} instead.")
    print(f"Kikuchi Workbench: {server.url}\nKeep this window open while you use the page. Close it, or press Ctrl+C, to stop.", flush=True)
    server.state["pool"].submit(lambda: library(gaas(), VOLTAGE_V).rows)  # start loading before the first upload
    if args.open:
        webbrowser.open(server.url)
    try:
        while server.thread.is_alive():
            server.thread.join(0.5)  # a plain join() would not see Ctrl+C on Windows
    except KeyboardInterrupt:
        server.stop()
