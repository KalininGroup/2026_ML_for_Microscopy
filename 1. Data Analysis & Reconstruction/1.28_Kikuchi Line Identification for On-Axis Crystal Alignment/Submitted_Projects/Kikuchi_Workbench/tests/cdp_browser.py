"""Minimal headless Chrome/Edge driver over the DevTools protocol. Copy of tests/cdp_browser.py of the project.

Nothing here touches the network beyond 127.0.0.1, and the browser gets a throw-away profile.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from tornado.websocket import websocket_connect

CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def find_browser() -> str | None:
    """Path of a Chromium-based browser; KV_BROWSER overrides the search."""
    override = os.environ.get("KV_BROWSER")
    if override:
        return override if Path(override).exists() else None
    return next((c for c in CANDIDATES if Path(c).exists()), None)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Browser:
    """One headless browser with one page, driven synchronously."""

    def __init__(self, exe: str, width: int = 1400, height: int = 1000):
        self.profile = tempfile.mkdtemp(prefix="kv-browser-")
        port = free_port()
        self.proc = subprocess.Popen(
            [exe, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={self.profile}",
             "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync",
             "--disable-background-networking", "--disable-component-update", "--disable-default-apps",
             "--disable-gpu", f"--window-size={width},{height}", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.loop = asyncio.new_event_loop()
        self.events: list[dict] = []
        self._id = 0
        self.ws = None
        try:
            self._connect(port)
            for domain in ("Page", "Runtime", "Network", "Log"):
                self.send(f"{domain}.enable")
            self.viewport(width, height)
        except BaseException:
            self.close()  # never leave the browser process or profile behind
            raise

    def _connect(self, port: int):
        deadline = time.time() + 30
        target = None
        while time.time() < deadline and target is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                    target = next((t for t in json.load(r) if t.get("type") == "page"), None)
            except OSError:
                time.sleep(0.2)
        if target is None:
            raise RuntimeError("browser did not start")

        async def connect():
            return await websocket_connect(target["webSocketDebuggerUrl"], max_message_size=1 << 28)

        self.ws = self.loop.run_until_complete(connect())

    async def _call(self, msg_id: int, payload: str, timeout: float):
        await self.ws.write_message(payload)
        while True:
            raw = await asyncio.wait_for(self.ws.read_message(), timeout)
            if raw is None:
                raise RuntimeError("DevTools connection closed")
            msg = json.loads(raw)
            if msg.get("id") == msg_id:
                return msg
            self.events.append(msg)

    def send(self, method: str, params: dict | None = None, timeout: float = 30):
        self._id += 1
        payload = json.dumps({"id": self._id, "method": method, "params": params or {}})
        msg = self.loop.run_until_complete(self._call(self._id, payload, timeout))
        if "error" in msg:
            raise RuntimeError(f"{method}: {msg['error']}")
        return msg.get("result", {})

    def pump(self, seconds: float = 0.05):
        """Collect events for a short while."""
        async def drain():
            try:
                while True:
                    raw = await asyncio.wait_for(self.ws.read_message(), seconds)
                    if raw is None:
                        return
                    self.events.append(json.loads(raw))
            except asyncio.TimeoutError:
                return
        self.loop.run_until_complete(drain())

    def evaluate(self, expression: str, await_promise: bool = False):
        r = self.send("Runtime.evaluate", {"expression": expression, "returnByValue": True, "awaitPromise": await_promise})
        if "exceptionDetails" in r:
            raise RuntimeError(f"JS error in {expression[:80]!r}: {r['exceptionDetails']}")
        return r["result"].get("value")

    def wait_for(self, expression: str, timeout: float = 20):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                value = self.evaluate(expression)
            except RuntimeError:  # e.g. the execution context is being replaced by a navigation
                value = None
            if value:
                return value
            self.pump(0.1)
        raise TimeoutError(f"timed out waiting for {expression}")

    def navigate(self, url: str):
        self.evaluate("window.__kvLoaded = false")
        self.send("Page.navigate", {"url": url})
        self.wait_for("document.readyState === 'complete' && window.__kvLoaded !== false")

    def viewport(self, width: int, height: int):
        self.send("Emulation.setDeviceMetricsOverride", {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False})

    def click(self, x: float, y: float):
        for kind in ("mousePressed", "mouseReleased"):
            self.send("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})

    def type_into(self, selector: str, text: str):
        """Replace the value of an input as a user would: focus, select all, type."""
        self.evaluate(f"(() => {{ const el = document.querySelector({json.dumps(selector)}); el.focus(); el.select(); }})()")
        self.send("Input.insertText", {"text": text})

    def set_files(self, selector: str, paths: list[str]):
        root = self.send("DOM.getDocument")["root"]["nodeId"]
        node = self.send("DOM.querySelector", {"nodeId": root, "selector": selector})["nodeId"]
        self.send("DOM.setFileInputFiles", {"nodeId": node, "files": paths})

    def screenshot(self, path: Path):
        data = self.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})["data"]
        Path(path).write_bytes(base64.b64decode(data))

    def requested_urls(self) -> list[str]:
        return [e["params"]["request"]["url"] for e in self.events if e.get("method") == "Network.requestWillBeSent"]

    def console_problems(self) -> list[str]:
        out = []
        for e in self.events:
            if e.get("method") == "Runtime.exceptionThrown":
                out.append(str(e["params"]["exceptionDetails"]))
            elif e.get("method") == "Log.entryAdded" and e["params"]["entry"]["level"] in ("error", "warning"):
                out.append(e["params"]["entry"]["text"])
            elif e.get("method") == "Runtime.consoleAPICalled" and e["params"]["type"] in ("error", "warning"):
                out.append(str(e["params"]["args"]))
        return out

    def close(self):
        async def close_ws():
            self.ws.close()

        try:
            if self.ws is not None:
                self.loop.run_until_complete(close_ws())
        finally:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            for _ in range(20):
                try:
                    shutil.rmtree(self.profile)
                    break
                except OSError:
                    time.sleep(0.25)
            self.loop.close()
