"""Fast light client for the virtual SEM: several requests in flight, images from the line stream (public API only)."""
import guard                                            # noqa: F401  (first: no scored run from this folder)
import http.client
import json
import random
import ssl
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from math import cos, sin
from pathlib import Path

import numpy as np
from semtwin import Client, TwinError
from websockets.sync.client import connect as ws_connect

HOST = "virtual-sem-hackathon.bracara-photonics.com"


def client(name="semtwin_32_teo-agent.json"):
    return Client("https://" + HOST, json.loads((Path.home() / ".config/mic_hackathon" / name).read_text())["key"], timeout=180.)


class Wires:
    """Warm HTTPS connections, one request each at a time."""

    def __init__(self, key, n=24):
        self.key, self.n, self.ctx = key, n, ssl.create_default_context()
        self.pool, self.free, self.lock = ThreadPoolExecutor(n), [], threading.Lock()
        for c in list(self.pool.map(lambda _: self.new(), range(n))):
            self.free.append(c)

    def new(self):
        c = http.client.HTTPSConnection(HOST, timeout=180, context=self.ctx)
        c.request("GET", "/v1/me", headers={"X-API-Key": self.key})
        c.getresponse().read()
        return c

    def call(self, method, path, body=None):
        guard.check(method, path)
        with self.lock:
            c = self.free.pop() if self.free else None
        c = c or self.new()
        h = {"X-API-Key": self.key, "Content-Type": "application/json"}
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
        r = c.getresponse()
        data = r.read()
        with self.lock:
            self.free.append(c)
        if r.status >= 400:
            try:
                b = json.loads(data)
            except ValueError:
                b = {}
            raise TwinError(r.status, b.get("message", data[:200]), b.get("code"), float(r.headers.get("retry-after") or 0) or None)
        return json.loads(data)

    def go(self, *a):
        return self.pool.submit(self.call, *a)


class Rig:
    def __init__(self, session, key, gap=.004, verbose=True, n=24):
        self.s, self.gap, self.verbose = session, gap, verbose
        self.base = session.base
        self.chunks, self.cond = [], threading.Condition()
        self.w = Wires(key, n)
        self.ws = ws_connect("wss://" + HOST + self.base + "/stream", max_size=8 * 2 ** 20, open_timeout=20)
        self.ws.send(json.dumps({"key": key}))
        threading.Thread(target=self._read, daemon=True).start()
        self.c = None
        self.log = []

    def _read(self):
        try:
            for msg in self.ws:
                if not isinstance(msg, bytes) or msg[:4] != b"SEM1":
                    continue
                n = struct.unpack("<I", msg[4:8])[0]
                h = json.loads(msg[8:8 + n])
                st = h.get("step", 1)
                if h.get("depth") == 8:
                    a = np.frombuffer(msg[8 + n:], np.uint8).reshape(h["rows"] // st, h["width"] // st).astype(np.uint16) * 257
                else:
                    a = np.frombuffer(msg[8 + n:], "<u2").reshape(h["rows"] // st, h["width"] // st)
                with self.cond:
                    self.chunks.append((h, a, time.time()))
                    self.cond.notify_all()
        except Exception as e:
            self.err = e

    def begin(self):
        self.t0 = time.time()
        st = self.w.call("GET", self.base + "/state")
        self.c, self.ro, self.run0 = st["controls"], st["readouts"], st.get("run")
        return st

    def used(self):
        r = self.w.call("GET", self.base + "/state").get("run")
        return r["time_used"], r["sim_used"], r["actions_used"]

    def fire(self, steps, gap=None):
        """steps: list of (controls dict or None, seconds). Sends set and wait of every step without waiting for the replies.
        Returns the wait replies in order."""
        gap = self.gap if gap is None else gap
        fut, want = [], dict(self.c)
        for v, sec in steps:
            v = {k: (float(x) if isinstance(x, (np.floating, float)) else x) for k, x in (v or {}).items()}
            want.update(v)
            if v:
                fut.append(("set", self.w.go("POST", self.base + "/controls", {"values": v}), None))
                time.sleep(gap)
            fut.append(("wait", self.w.go("POST", self.base + "/wait", {"seconds": sec}), dict(want)))
            time.sleep(gap)
        out = []
        for kind, f, w in fut:
            r = f.result()
            if kind == "wait":
                bad = {k: (w[k], r["controls"].get(k)) for k in w if isinstance(w[k], (int, float)) and
                       abs(r["controls"].get(k, w[k]) - w[k]) > 1e-9 + 1e-6 * abs(w[k])}
                out.append((r, bad))
        self.c, self.ro = out[-1][0]["controls"], out[-1][0]["readouts"]
        return out

    def image(self, t, t_from=-1, res=1):
        """The frame as last scanned at instrument time t, from the stream (rows newer than t_from)."""
        H, W = 768 // res, 1024 // res
        dl, late = time.time() + 20, 0
        while True:
            img, age = np.zeros((H, W), np.uint16), np.full(H, -1.)
            with self.cond:
                for h, a, _ in self.chunks:
                    if t_from < h["t"] <= t + 1e-6 and h.get("step", 1) == res:
                        r0 = h["row0"] // res
                        img[r0:r0 + len(a)] = a
                        age[r0:r0 + len(a)] = h["t"]
                last = max((c[0]["t"] for c in self.chunks), default=-1)
                if last >= t - .051:                     # all lines have arrived: do not wait longer for missing ones
                    late += 1
                if (age >= 0).all() or time.time() > dl or late > 6:
                    return img.astype(np.float32) / 65535, age
                self.cond.wait(.05)


def practice(task, c, rng=None):
    """Open a new practice sample. Same extra random start as the organisers' notebook."""
    from semlib.scope import patient, random_start
    from semtwin import Session
    assert task.startswith("try-hunt-")
    st = patient(lambda: c.challenge(task))["status"]
    for s in patient(c.sessions):
        if s.challenge == task:
            try:
                patient(s.give_up)
            except TwinError as e:
                print("leftover session:", e)
                time.sleep(5)
            st = "done"
    if st == "available":
        s = patient(lambda: c.start(task))
    else:
        r = patient(lambda: c.request("POST", f"/v1/challenges/{task}/restart")).json()
        s = Session(c, r["id"], r["challenge"]["clock"], r["challenge"])
    return s
