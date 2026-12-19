"""Thin, safe wrapper around the organisers' client: practice-only guard, retries, budget counting, image log.

Everything the solvers see comes through here: images, read-outs and control values. Automatic procedures
(autoFocus, autoCB, ...) are refused also in the sandbox, because scored runs lock them.
"""
import json
import random
import time
from math import cos, radians, sin, sqrt, tau
from pathlib import Path

import httpx
import numpy as np
from semtwin import Client, TwinError

SCALE = 1.0020      # true pixel / nominal pixel, measured with the stage: the same detail at 8 stage positions, several sessions
URL = "https://virtual-sem-hackathon.bracara-photonics.com"
KEYS = {"hunt": "semtwin_32.json", "metro": "semtwin_33.json"}


def connect(which):
    """Client for one competition ('hunt' or 'metro'); the key stays in the user's config folder."""
    path = Path.home() / ".config/mic_hackathon" / KEYS[which]
    return Client(URL, json.loads(path.read_text())["key"], timeout=180.0)


def patient(call, tries=12):
    """Repeat a call the server did not execute (429, 503) or that failed on the network."""
    for i in range(tries):
        try:
            return call()
        except TwinError as e:
            if i == tries - 1 or e.status not in (429, 500, 502, 503, 504) or e.code == "session_limit":
                raise
            time.sleep(min(e.retry_after or 3.0, 30.0))
        except httpx.HTTPError:
            if i == tries - 1:
                raise
            time.sleep(3.0)


class Budget(RuntimeError):
    """The run is close to its time or action limit."""


class BeamLost(RuntimeError):
    """The column is no longer aligned although we did not touch it."""


class Scope:
    """One open microscope. `c` mirrors the controls, `ro` the last read-outs.

    wrap: function applied to the session (scored_run.py uses it to record every call); max_wall: limit of real time [s]."""

    GEOMETRY = {"stageX", "stageY", "wd", "tilt", "rot", "mag", "hv", "spot", "detector", "res"}

    def __init__(self, session, challenge=None, max_time=600.0, max_actions=150, log=None, verbose=True, wrap=None,
                 max_wall=None):
        self.s, self.challenge, self.max_wall = wrap(session) if wrap else session, challenge, max_wall
        self.max_time, self.max_actions = max_time, max_actions
        self.actions = 0
        self.frames = 0
        self.moved = True
        self.wall0 = time.time()
        st = patient(self.s.state)
        self.c, self.ro = st["controls"], st["readouts"]
        self.t0 = self.ro["t"]
        used = st.get("run")
        if used:                                 # a run that was already open: count what the server has counted
            self.actions, self.t0 = used["actions_used"], self.t0 - used["sim_used"]
            self.wall0 -= used["wall_used"]
        self.log = Path(log) if log else None
        if self.log:
            self.log.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose

    @property
    def sim(self):
        return self.ro["t"] - self.t0

    def say(self, *a):
        if self.verbose:
            print(f"[{self.sim:6.1f}s {self.actions:3d}a {time.time() - self.wall0:5.0f}w]", *a, flush=True)

    def set(self, **v):
        """Change controls; one call is one action. Values already in place are dropped."""
        v = {k: x for k, x in v.items() if self.c.get(k) != x}
        if not v:
            return
        if self.actions >= self.max_actions - 2:
            raise Budget("actions")
        self.moved = self.moved or bool(self.GEOMETRY & v.keys())
        v = {k: (float(x) if isinstance(x, np.floating) else x) for k, x in v.items()}
        r = patient(lambda: self.s.set(**v))
        self.actions += 1
        self.c.update(r["applied"])

    def wait(self, sec):
        if self.sim + sec > self.max_time - 5:
            raise Budget("time")
        if self.max_wall and time.time() - self.wall0 > self.max_wall:      # scored runs count real time
            raise Budget("wall-clock time")
        r = patient(lambda: self.s.wait(sec))
        self.ro, self.c = r["readouts"], {**self.c, **r["controls"]}

    def frame(self, name=None, **v):
        """Set controls, scan one whole frame, return it as float in 0..1 at the scan resolution."""
        self.set(**v)
        step = 1024 // int(str(self.c["res"]).split("x")[0])
        if self.moved:
            self.wait(0.6)         # the stage settles; otherwise strips of the old field stay in the image
            self.moved = False
        ro = patient(self.s.readouts)
        self.wait(ro["frameTime"] * 1.01 + 0.06)
        if self.ro["gunTransmission"] < .7:        # aligned it is 1.0; a few runs lost it suddenly, and the images were noise
            raise BeamLost(f"only {self.ro['gunTransmission']:.2f} of the beam arrives: align and solve again "
                           f"{ {k: round(self.c[k], 3) for k in ('gtX', 'gtY', 'gsX', 'gsY')} }")
        img = patient(self.s.image).astype(np.float32) / 65535.0
        if step > 1:
            img = img[step // 2::step, step // 2::step]
        self.frames += 1
        if self.log and name:
            np.save(self.log / f"{self.frames:03d}_{name}.npy", (img * 65535).astype(np.uint16))
            with open(self.log / "frames.csv", "a") as f:                        # image number, name, pixel size [m]
                f.write(f"{self.frames},{name},{self.px:.6e}\n")
        return img

    def centre_on(self, u, v, shape, **kw):
        """Stage values that bring image pixel (u, v) to the centre. Exact at zero tilt and zero stage rotation."""
        du, dv = (u - shape[1] / 2 + .5) * self.px, (v - shape[0] / 2 + .5) * self.px
        c, s = cos(self.c["srot"]), sin(self.c["srot"])
        return dict(stageX=self.c["stageX"] - (du * c + dv * s),
                    stageY=self.c["stageY"] - (dv * c - du * s), **kw)

    def tilted(self, t, stageX, stageY, focus, **kw):
        """Same surface point centred and in focus at tilt t, from its stage position and focus at zero tilt.

        The surface lies h = wd - focus above the tilt axis, so it swings sideways by h tan(t) (compensated with
        stage Y) and the beam meets it h / cos(t) above the axis."""
        h = self.c["wd"] - focus
        return dict(tilt=t, stageX=stageX, stageY=stageY + h * np.tan(t), focus=self.c["wd"] - h / cos(t), **kw)

    @property
    def px(self):
        """Size of one pixel of the returned image [m] at the current magnification and scan resolution."""
        return SCALE * 0.127 / self.c["mag"] / int(str(self.c["res"]).split("x")[0])

    def close(self):
        try:
            if self.challenge:
                patient(self.s.give_up)
            else:
                patient(self.s.close)
        except TwinError as e:
            if e.status not in (404, 409):
                raise


def random_start(controls, rng, which):
    """The organisers' random start (randomizer.py of the two starter kits), in one function."""
    def signed(a, b):
        return rng.choice([-1, 1]) * rng.uniform(a, b)
    r, th, wd = 1e-6 * sqrt(rng.uniform(350 ** 2, 425 ** 2)), rng.uniform(0, tau), rng.uniform(.009, .012)
    v = dict(stageX=r * cos(th), stageY=r * sin(th), rot=radians(rng.uniform(20, 340)),
             tilt=radians(rng.uniform(22, 34)), srot=radians(signed(25, 75)), wd=wd,
             focus=wd - 85e-6 + signed(350, 560) * 1e-6, bsX=signed(8, 16) * 1e-6, bsY=signed(8, 16) * 1e-6,
             stigX=rng.uniform(-.045, .045), stigY=rng.uniform(-.045, .045), mag=rng.randrange(750, 1451, 10),
             spot=rng.randint(5, 7), hv=rng.randrange(2500, 8500, 500), dwell=rng.choice([.6e-6, 1e-6, 1.5e-6]),
             brightness=rng.randint(3, 12), contrast=rng.randint(46, 63), detector=rng.choice(["etd", "bse"]),
             res=rng.choice(["512x384", "1024x768"]))
    lim = {"hunt": ((.33, .365), (.295, .35)), "metro": ((.35, .38), (.27, .31))}[which]
    for p, (lo, hi) in zip(("gt", "gs"), lim):
        a, m = rng.uniform(0, tau), rng.uniform(lo, hi)
        v[p + "X"], v[p + "Y"] = controls[p + "X"] + m * cos(a), controls[p + "Y"] + m * sin(a)
    return v


def open_sandbox(which, specimen, seed, start_seed=None, **kw):
    """Open the unscored sandbox of a specimen and misalign it as the organisers do."""
    c = connect(which)
    for s in patient(c.sessions):
        if s.challenge is None:
            patient(s.close)
    s = patient(lambda: c.session(specimen, seed=seed))
    v = random_start(patient(s.get), random.Random(seed if start_seed is None else start_seed), which)
    patient(lambda: s.set(**v))
    return Scope(s, **kw)


def open_task(which, task_id, allow_scored=False, new_sample=True, **kw):
    """Open a practice task ('try-...'). A scored task is refused unless allow_scored is True."""
    if not task_id.startswith("try-") and not allow_scored:
        raise PermissionError(f"{task_id} is a scored task: one answer only. Refused without allow_scored.")
    c = connect(which)
    practice = task_id.startswith("try-")
    if practice:
        status = patient(lambda: c.challenge(task_id))["status"]
        for s in patient(c.sessions):              # end a leftover run of the same practice task
            if s.challenge == task_id:
                patient(s.give_up)
                status = "done"
        if status != "available" and new_sample:
            r = patient(lambda: c.request("POST", f"/v1/challenges/{task_id}/restart")).json()
            from semtwin import Session
            s = Session(c, r["id"], r["challenge"]["clock"], r["challenge"])
        else:
            s = patient(lambda: c.start(task_id))
        rng = random.Random()
        v = random_start(patient(s.get), rng, which)
        v = {k: x for k, x in v.items() if k[:2] not in ("gt", "gs")}
        patient(lambda: s.set(**v))                # same extra randomisation as the practice notebook
    else:
        s = patient(lambda: c.start(task_id))
    return Scope(s, challenge=task_id, **kw)
