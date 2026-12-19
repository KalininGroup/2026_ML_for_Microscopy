"""Offline microscope: same interface as `Instrument`, no API key, no rate limit, no sandbox.

`FakeInstrument` IS an `Instrument` wrapped around a `FakeSession`, so the ledger, the
touch-alarm guard and trace events behave exactly as on the real server.

Sources of the specimen (a `Scene`):
    FakeInstrument.for_challenge("um-mems-width", seed=3)     synthetic scene with exact ground truth
    FakeInstrument.from_fixture("fixtures/soimems/1")         recorded sandbox tiles + recorded truth

Physics (plausible, not exact; tune constants below against fixtures):
    defocus   -> Gaussian blur, sigma = ALPHA * |focus - focus*| / pixel
    stigmator -> the two axes focus at focus* +/- K_STIG * (stigX - stigX*); stigY error adds isotropic blur
    gun tilt/shift error -> transmitted current drops -> fewer electrons -> noisier image
    aperture error -> wobble swing meter + a little blur; stig-centre error -> its meter
    stage / mag / srot / rot / tilt -> the view (see scene.view_to_world)
In a scored-like fake (scored=True, the default for challenges) the auto procedures are
locked like in the real challenge; with scored=False they snap to the truth like the sandbox.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from microscopy.instrument.client import Instrument
from microscopy.instrument.scene import H, Scene, W

ALPHA = 2e-3  # beam convergence half-angle [rad]: blur sigma per metre of defocus
K_STIG = 2e-4  # astigmatic focal split [m] per unit of stigmator error
GUN_WIDTH = 0.05  # ~4 % after `misalign`, like the sandbox; transmission = exp(-|gun error|^2 / GUN_WIDTH)
WOBBLE_PX_PER_UNIT = 35.0
SC_PX_PER_UNIT = 6.0
TOUCH_MARGIN_M = 1e-4  # fake alarm fires within this of wdMin (the wd control bottoms out at wdMin)
E_PER_PX_REF = 28.7  # electrons/px at spot 3, dwell 1 us, full transmission (sandbox panel)
I_REF = 4.6e-12  # probe current [A] at spot 3

SCHEMA = json.loads((Path(__file__).with_name("schema_snapshot.json")).read_text())
ALL_ACTIONS = tuple(SCHEMA["actions"])
AUTO_ACTIONS = ("autoFocus", "autoStig", "autoSource", "autoLens", "autoStigCentre",
                "autoContrast", "autoBrightness", "autoCB")
CHALLENGE_LOCKED = AUTO_ACTIONS + ("clearHistory", "load", "misalign", "unload")
TRUTH_KEYS = ("stigX", "stigY", "gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY")


class FakeTwinError(RuntimeError):
    """Same attributes as semtwin.TwinError so Instrument's retry logic treats it the same."""

    def __init__(self, status: int, detail: Any, code: str | None = None, retry_after: float | None = None):
        super().__init__(f"{status}: {detail}")
        self.status, self.detail, self.code, self.retry_after = status, detail, code, retry_after


class FakeSession:
    """Implements the RawSession protocol (instrument/client.py) against a Scene."""

    def __init__(self, scene: Scene, seed: int = 0, locked: tuple[str, ...] = (), challenge_id: str | None = None,
                 tolerance: float | None = None):
        self.scene = scene
        self.rng = np.random.default_rng(seed)
        self.locked = set(locked)
        self.challenge_id = challenge_id
        self.tolerance = tolerance
        self.t = 0.0
        self.vacuum, self.beam = "vac", True
        self.closed = False
        self.submissions: list[dict] = []
        self._ranges = {c["key"]: c for c in SCHEMA["controls"]}
        self.c: dict[str, Any] = {c["key"]: c.get("value") for c in SCHEMA["controls"]}
        self.c.update(specimen=scene.name, seed=seed, wd=0.01, stageX=0.0, stageY=0.0, srot=0.0, rot=0.0, tilt=0.0)
        self.c["focus"] = self.c["wd"] + scene.truth.get("focus_offset", 0.0)
        for k in TRUTH_KEYS:
            self.c[k] = scene.truth.get(k, 0.0)
        self.c.update({k: v for k, v in scene.initial.items() if k in self._ranges})

    # ---- truth helpers ------------------------------------------------------
    def focus_true(self) -> float:
        return float(self.c["wd"]) + self.scene.truth.get("focus_offset", 0.0)

    def errors(self) -> dict[str, float]:
        tr = self.scene.truth
        e = {k: float(self.c[k]) - tr.get(k, 0.0) for k in TRUTH_KEYS}
        e["focus"] = float(self.c["focus"]) - self.focus_true()
        return e

    def transmission(self) -> float:
        e = self.errors()
        g2 = e["gtX"] ** 2 + e["gtY"] ** 2 + e["gsX"] ** 2 + e["gsY"] ** 2
        return float(math.exp(-g2 / GUN_WIDTH))

    # ---- RawSession API -----------------------------------------------------
    def schema(self) -> dict:
        controls = [dict(c, value=self.c.get(c["key"])) for c in SCHEMA["controls"]]
        return {"controls": controls, "actions": [a for a in ALL_ACTIONS if a not in self.locked]}

    def get(self) -> dict:
        return dict(self.c)

    def set(self, **values: Any) -> dict:
        applied, errors = {}, {}
        for k, v in values.items():
            spec = self._ranges.get(k)
            if spec is None:
                raise FakeTwinError(422, f"unknown control {k}", "unknown_control")
            if k in ("specimen", "seed") and self.challenge_id:
                errors[k] = "locked"
                continue
            if spec.get("kind") == "number":
                v = float(min(max(float(v), spec["min"]), spec["max"]))
            self.c[k] = v
            applied[k] = v
        return {"ok": not errors, "applied": applied, "errors": errors}

    def act(self, name: str) -> dict:
        if name not in ALL_ACTIONS or name in self.locked:
            raise FakeTwinError(422, f"action {name} unknown or locked", "unknown_action")
        tr = self.scene.truth
        if name == "autoFocus":
            self.c["focus"] = self.focus_true()
        elif name == "autoStig":
            self.c["stigX"], self.c["stigY"] = tr.get("stigX", 0.0), tr.get("stigY", 0.0)
        elif name == "autoSource":
            for k in ("gtX", "gtY", "gsX", "gsY"):
                self.c[k] = tr.get(k, 0.0)
        elif name == "autoLens":
            self.c["apX"], self.c["apY"] = tr.get("apX", 0.0), tr.get("apY", 0.0)
        elif name == "autoStigCentre":
            self.c["scX"], self.c["scY"] = tr.get("scX", 0.0), tr.get("scY", 0.0)
        elif name in ("autoContrast", "autoBrightness", "autoCB"):
            self.c["contrast"], self.c["brightness"] = 50.0, 0.0
        elif name == "misalign":
            self.misalign()
        elif name == "zeroStig":
            self.c["stigX"] = self.c["stigY"] = 0.0
        elif name == "home":
            self.c["stageX"] = self.c["stageY"] = 0.0
        elif name == "beamShiftReset":
            self.c["bsX"] = self.c["bsY"] = 0.0
        elif name == "vent":
            self.vacuum, self.beam = "vented", False
        elif name == "pump":
            if self.vacuum == "vac":
                raise FakeTwinError(422, "Chamber is already pumped.", "instrument_refused")
            self.vacuum = "pumping"
            self._pump_done = self.t + 30.0
        elif name == "beamOn":
            if self.vacuum != "vac":
                raise FakeTwinError(422, "Vacuum not ready.", "instrument_refused")
            if self.beam:
                raise FakeTwinError(422, "Beam is already on.", "instrument_refused")
            self.beam = True
        elif name == "beamOff":
            self.beam = False
        return {"ok": True}

    def misalign(self) -> None:
        """Random column misalignment around the truth (the sandbox `misalign` action)."""
        tr = self.scene.truth
        for k in TRUTH_KEYS:
            self.c[k] = float(np.clip(tr.get(k, 0.0) + self.rng.uniform(-0.35, 0.35), -1, 1))
        self.c["focus"] = self.focus_true() + float(self.rng.uniform(-6e-4, 6e-4))

    def apply_start(self, controls: dict) -> None:
        """Challenge start state without touching the ledger: public start controls + hidden misalignment."""
        self.set(**{k: v for k, v in controls.items() if k in self._ranges})
        self.misalign()

    def wait(self, seconds: float) -> dict:
        self.t += min(max(float(seconds), 0.0), 60.0)
        if self.vacuum == "pumping" and self.t >= getattr(self, "_pump_done", 0.0):
            self.vacuum = "vac"
        return {"ok": True, "t": self.t, "frames": 0, "readouts": self.readouts(), "controls": self.get()}

    def scan_shape(self) -> tuple[int, int]:
        w, h = (int(x) for x in str(self.c.get("res", "1024x768")).split("x"))
        return h, w

    def frame_time(self) -> float:
        h, w = self.scan_shape()
        return h * w * float(self.c["dwell"]) * 1.65 + 0.003

    def probe_current(self) -> float:
        return I_REF * 2.0 ** (float(self.c["spot"]) - 3.0) * self.transmission() if self.beam else 0.0

    def readouts(self) -> dict:
        mag = float(self.c["mag"])
        hfw = 0.127 / mag
        e = self.errors()
        wd_min = 0.003
        tr = self.transmission()
        epp = self.electrons_per_px()
        return {
            "t": self.t, "vacuum": self.vacuum, "lowVac": False, "pressure": 3.8e-4 if self.vacuum == "vac" else 1e5,
            "sampleLoaded": True, "coat": self.c.get("coat", "none"), "beam": self.beam, "beamLevel": 1,
            "emission": 9.7e-5, "probeCurrent": self.probe_current(), "hv": self.c["hv"], "landing": self.c["hv"],
            "mag": mag, "hfw": hfw, "pixel": hfw / W, "focus": self.c["focus"], "spot": self.c["spot"],
            "dwell": self.c["dwell"], "frameTime": self.frame_time(), "detector": self.c.get("detector", "etd"),
            "stage": {"x": self.c["stageX"], "y": self.c["stageY"], "wd": self.c["wd"],
                      "tilt": self.c["tilt"], "rot": self.c["rot"]},
            "wdMin": wd_min, "touchAlarm": float(self.c["wd"]) < wd_min + TOUCH_MARGIN_M, "charging": False,
            "gunTransmission": tr, "scan": {"progress": 1.0, "frozen": False, "capture": False, "tv": False, "frame": 1},
            "xover": None, "message": "",
            "panel": {
                "instMeta": "Ready — imaging." if self.beam else "Beam off.",
                "lensMeta": f"Obj. lens 1.7481 A · sample WD {float(self.c['wd']) * 1e3:.2f} mm · "
                            f"DoF ≈ {self.depth_of_field() * 1e6:.1f} µm",
                "hfwMeta": f"HFW {hfw * 1e6:.0f} µm · pixel {hfw / W * 1e9:.0f} nm",
                "spotMeta": f"Probe ≈ 4.83 nm · I ≈ {self.probe_current() * 1e12:.1f} pA · {epp:.1f} e⁻/px",
                "apMeta": f"Wobble image swing ≈ {WOBBLE_PX_PER_UNIT * math.hypot(e['apX'], e['apY']):.1f} px · "
                          "aim for 0 (no sideways motion)",
                "scMeta": f"Image shift on stigmating ≈ {SC_PX_PER_UNIT * math.hypot(e['scX'], e['scY']):.1f} px "
                          "per modulation · aim for 0",
                "gunMeta": f"Transmitted beam current {tr * 100:.0f} % · Source Tilt for maximum brightness "
                           "(Crossover), then Source Shift (Modulator)",
                "stigMeta": "-",
            },
        }

    def depth_of_field(self) -> float:
        return 0.48 * (0.127 / float(self.c["mag"]) / W) / ALPHA  # ~98 um at mag 300, like the sandbox panel

    def electrons_per_px(self) -> float:
        return E_PER_PX_REF * (float(self.c["dwell"]) / 1e-6) * (self.probe_current() / I_REF)

    def render(self) -> np.ndarray:
        hs, ws = self.scan_shape()
        if not self.beam:
            return np.zeros((H, W), np.uint16)
        replay = self._replay_frame()
        if replay is not None:
            return replay
        clean = self.scene.render_clean(self.c, (hs, ws))
        pixel_s = 0.127 / float(self.c["mag"]) / W * (W / ws)
        e = self.errors()
        ap = math.hypot(e["apX"], e["apY"])
        sx = ALPHA * abs(e["focus"] + K_STIG * e["stigX"]) / pixel_s
        sy = ALPHA * abs(e["focus"] - K_STIG * e["stigX"]) / pixel_s
        iso = ALPHA * K_STIG * abs(e["stigY"]) / pixel_s + 0.3 * ap
        sig_y, sig_x = math.hypot(sy, iso), math.hypot(sx, iso)
        if max(sig_x, sig_y) > 0.2:
            clean = ndimage.gaussian_filter(clean, (min(sig_y, 200), min(sig_x, 200)), mode="nearest")
        n = max(self.electrons_per_px(), 1e-3)
        counts = self.rng.poisson(np.clip(clean, 0, None) * n + 0.05 * n) / n  # shot noise
        gain = float(self.c["contrast"]) / 50.0
        offset = float(self.c["brightness"]) / 100.0
        img = np.clip((counts - 0.5) * gain + 0.5 + offset, 0.0, 1.0) * 65535.0
        img = img.astype(np.uint16)
        if (hs, ws) != (H, W):  # the server upsamples reduced scans to 768x1024
            img = np.repeat(np.repeat(img, H // hs, axis=0), W // ws, axis=1)
        return img

    def _replay_frame(self) -> np.ndarray | None:
        """Recorded frame whose controls match the current ones (fixtures only)."""
        for fr in reversed(self.scene.frames):  # most recent recording wins
            c = fr["controls"]
            if all(_close(self.c.get(k), v) for k, v in c.items()):
                return fr["image"]
        return None

    def image(self) -> np.ndarray:
        return self.render()

    def acquire(self) -> tuple[np.ndarray, dict]:
        ro = self.wait(self.frame_time() + 0.05)["readouts"]
        return self.image(), ro

    def state(self) -> dict:
        return {"readouts": self.readouts(), "controls": self.get()}

    def submit(self, **answer: Any) -> dict:
        """Judge like the server would, using the scene's hidden target (for offline end-to-end tests)."""
        target = self.scene.targets.get(self.challenge_id or "", {})
        correct = False
        if "value" in answer and "value" in target and self.tolerance is not None:
            correct = abs(answer["value"] - target["value"]) <= self.tolerance * abs(target["value"])
        self.submissions.append(answer)
        return {"correct": correct, "reason": "" if correct else "value out of tolerance",
                "score": None, "attempts_left": 0, "status": "solved" if correct else "failed"}

    def close(self) -> None:
        self.closed = True


def _close(a: Any, b: Any) -> bool:
    if isinstance(b, (int, float)) and isinstance(a, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9 + 1e-6 * abs(float(b))
    return a == b


class FakeInstrument(Instrument):
    """`Instrument` over a FakeSession. `inst.s.scene` holds the hidden truth for the harness."""

    def __init__(self, scene: Scene, seed: int = 0, locked: tuple[str, ...] = (), challenge_id: str | None = None,
                 tolerance: float | None = None):
        super().__init__(FakeSession(scene, seed, locked, challenge_id, tolerance), max_rps=1e9)

    @property
    def scene(self) -> Scene:
        return self.s.scene

    @classmethod
    def for_challenge(cls, challenge_id: str, seed: int = 1, scored: bool = True) -> FakeInstrument:
        """Synthetic scene for a challenge. scored=True locks the autos like the real challenge."""
        from microscopy import challenges
        from microscopy.instrument.synthetic import synthetic_scene

        spec = challenges.spec(challenge_id)
        scene = synthetic_scene(challenge_id, seed)
        inst = cls(scene, seed, CHALLENGE_LOCKED if scored else (), challenge_id, spec.tolerance)
        if scored:  # start where the real challenge starts
            inst.s.apply_start(challenges.snapshot()[challenge_id]["start"]["controls"])
        return inst

    @classmethod
    def from_fixture(cls, path: str | Path, challenge_id: str | None = None, scored: bool = False) -> FakeInstrument:
        """Scene from a recorded fixture directory (see scripts/record.py)."""
        from microscopy.instrument.fixtures import load_scene

        scene, seed = load_scene(Path(path))
        tol = None
        if challenge_id:
            from microscopy import challenges

            tol = challenges.spec(challenge_id).tolerance
        return cls(scene, seed, CHALLENGE_LOCKED if scored else (), challenge_id, tol)
