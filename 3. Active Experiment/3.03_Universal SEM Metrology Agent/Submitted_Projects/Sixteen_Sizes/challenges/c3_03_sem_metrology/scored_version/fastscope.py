"""Scope with one round trip per image: controls are sent together with the wait, the image comes from the line stream."""
import guard                                            # noqa: F401
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import rig
from semlib import scope
from semlib.scope import BeamLost, Budget, Scope, TwinError

DEPTH8 = True
GAP = .06                                              # the wait leaves this long after its controls


class FastScope(Scope):
    def __init__(self, session, key, wires=None, **kw):
        self.w = wires or rig.Wires(key, 4)
        self.r = rig.Rig.__new__(rig.Rig)
        self.r.chunks, self.r.cond, self.r.base = [], threading.Condition(), session.base
        self.saver = ThreadPoolExecutor(1)
        f = self.w.pool.submit(self._open, session, key)
        self.calls = []
        self.todo, self.trace, self.mark, self.late, self.t_wait = {}, [], 0, 0, 0.
        super().__init__(session, **kw)
        self.todo = {}
        self.tr = time.time()
        f.result()

    def _open(self, session, key):
        self.r.ws = rig.ws_connect("wss://" + rig.HOST + session.base + "/stream", max_size=8 * 2 ** 20, open_timeout=20)
        self.r.ws.send(json.dumps({"key": key}))
        if DEPTH8:
            self.r.ws.send(json.dumps({"depth": 8}))       # one byte for each pixel: the shot noise is much larger than one step
        threading.Thread(target=self.r._read, daemon=True).start()

    def set(self, **v):
        """Only noted here; sent with the next wait (or by flush)."""
        v = {k: (float(x) if isinstance(x, (np.floating, float)) else x) for k, x in v.items() if self.c.get(k) != x}
        if not v:
            return
        self.moved = self.moved or bool(self.GEOMETRY & v.keys())
        self.todo.update(v)
        self.c.update(v)

    def _post(self, what, body, tries=15):
        t = time.time()
        r = self._send(what, body, tries)
        if self.log:
            run = (r.get("run") or {})
            self.calls.append(dict(time=round(t, 3), call=what, body=body, took=round(time.time() - t, 3), used=run.get("time_used")))
            if what == "wait":
                z, self.calls = self.calls, []
                self.saver.submit(self._write_calls, z)
        return r

    def _write_calls(self, z):
        with open(self.log / "calls.jsonl", "a") as f:
            f.writelines(json.dumps(q, default=str) + "\n" for q in z)

    def _send(self, what, body, tries):
        for i in range(tries):
            try:
                return self.w.call("POST", f"{self.s.base}/{what}", body)
            except TwinError as e:
                if i == tries - 1 or e.status not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(min(e.retry_after or 1., 10.))
            except OSError:
                if i == tries - 1:
                    raise
                time.sleep(.5)

    def flush(self):
        if self.todo:
            v, self.todo = self.todo, {}
            if self.actions >= self.max_actions - 2:
                raise Budget("actions")
            self.actions += 1
            self.c.update(self._post("controls", {"values": v})["applied"])

    def wait(self, sec):
        if self.sim + sec > self.max_time - 5:
            raise Budget("time")
        if self.max_wall and time.time() - self.wall0 > self.max_wall:
            raise Budget("wall-clock time")
        t0 = time.time()
        v, self.todo = self.todo, {}
        if v:
            # A request can overtake another. Every set carries its own mark, a shift of the focus by less than 10 nm, which
            # comes back in the header of the scanned lines: it proves with which settings they were scanned.
            self.mark = self.mark % 99 + 1
            want = self.c["focus"]
            v["focus"] = want + self.mark * 1e-10
            if self.actions >= self.max_actions - 2:
                raise Budget("actions")
            self.actions += 1
            f = self.w.pool.submit(self._post, "controls", {"values": v})
            time.sleep(GAP)
            for k in range(4):
                t_before = self.t_wait = self.ro["t"]
                r = self._post("wait", {"seconds": float(sec)})
                f.result()
                if self._marked(t_before, r["t"], v["focus"]):
                    break
                self.ro = r["readouts"]
                self.late += 1
            else:
                raise RuntimeError("the controls never reached the scanned lines")
            r["controls"]["focus"] = want
        else:
            self.t_wait = self.ro["t"]
            want = self.c["focus"]
            r = self._post("wait", {"seconds": float(sec)})
            r["controls"]["focus"] = want
        c = r["controls"]
        self.ro, self.c = r["readouts"], {**self.c, **c}
        self.trace.append((t0 - self.wall0, time.time() - t0, t0 - self.tr, (r.get('run') or {}).get('time_used'), float(sec), str(self.c['res'])))
        self.tr = time.time()

    def _marked(self, t0, t1, focus):
        """True if all lines scanned between the instrument times t0 and t1 carry this focus value."""
        end = time.time() + 5
        with self.r.cond:
            while time.time() < end:
                h = [c[0] for c in self.r.chunks if c[0]["t"] > t0 + 1e-6]
                if h and h[-1]["t"] >= t1 - .051:
                    return all(abs(x["settings"]["focus"] - focus) < 4e-11 for x in h)
                self.r.cond.wait(.02)
        return False

    def frame_time(self):
        st = 1024 // int(str(self.c["res"]).split("x")[0])
        return max(1.3, 1.0371 * 1024 * 768 * self.c["dwell"]) / st ** 2

    def frame(self, name=None, **v):
        self.set(**v)
        st = 1024 // int(str(self.c["res"]).split("x")[0])
        ft = self.frame_time()
        settle = .6 if self.moved else 0.
        self.moved = False
        self.wait(settle + ft * 1.01 + .06)
        for _ in range(3):
            img, age = self.r.image(self.ro["t"], self.t_wait + settle, st)
            if age.min() > 0:
                break
            self.say("frame not complete", self.ro["frameTime"], ft)
            t_wait = self.t_wait
            self.wait(ft * .5 + .05)
            self.t_wait = t_wait
        if self.ro["gunTransmission"] < .7:
            raise BeamLost(f"only {self.ro['gunTransmission']:.2f} of the beam arrives")
        with self.r.cond:                               # old lines are not needed any more
            self.r.chunks[:] = [c for c in self.r.chunks if c[0]["t"] > self.ro["t"] - 2.]
        self.frames += 1
        self.tr = time.time()
        if self.log and name:
            n, px = self.frames, self.px
            self.saver.submit(self._save, n, name, img, px, (self.c['focus'], self.c['stigX'], self.c['stigY'], self.c['mag'], self.c['stageX'], self.c['stageY'], self.c['wd']))
        return img

    def _save(self, n, name, img, px, meta=()):
        np.save(self.log / f"{n:03d}_{name}.npy", (img * 65535).astype(np.uint16))
        with open(self.log / "frames.csv", "a") as f:
            f.write(f"{n},{name},{px:.6e}," + ",".join(f"{q:.9g}" for q in meta) + "\n")

    def finish(self, give_up):
        """Close; a scored run is left as it is (solved, or open for --resume)."""
        if give_up:
            return self.close()
        self.saver.shutdown(wait=True)
        try:
            self.r.ws.close()
        except Exception:
            pass

    def close(self):
        self.saver.shutdown(wait=True)
        try:
            self.r.ws.close()
        except Exception:
            pass
        super().close()


def open_run(task, name, **kw):
    """The run that counts. guard.py refuses it unless scored_run.py has allowed this task."""
    c = rig.client(name)
    w = rig.Wires(c.key, 4)                              # connections ready before the clock starts
    s = scope.patient(lambda: c.start(task))
    return FastScope(s, c.key, w, challenge=task, **kw)


def open_practice(task, name="semtwin_32_teo-agent.json", **kw):
    c = rig.client(name)
    w = rig.Wires(c.key, 4)
    s = rig.practice("try-" + task, c)
    kw.setdefault("max_actions", 420)
    return FastScope(s, c.key, w, challenge="try-" + task, **kw)


def open_sand(specimen, seed, start_seed=None, name="semtwin_33_teo-agent.json", **kw):
    """Ungraded sandbox of 3.3: any public specimen and seed, with the organisers' random start."""
    c = rig.client(name)
    w = rig.Wires(c.key, 4)
    for k in range(6):
        for s in scope.patient(c.sessions):
            if s.challenge is None:
                scope.patient(s.close)
        try:
            s = scope.patient(lambda: c.session(specimen, seed=seed))
            break
        except TwinError as e:
            if e.code != "session_limit" or k == 5:
                raise
            time.sleep(10)
    v = scope.random_start(scope.patient(s.get), scope.random.Random(seed if start_seed is None else start_seed), "metro")
    scope.patient(lambda: s.set(**v))
    kw.setdefault("max_actions", 900)
    kw.setdefault("max_time", 3000.)
    return FastScope(s, c.key, w, **kw)
