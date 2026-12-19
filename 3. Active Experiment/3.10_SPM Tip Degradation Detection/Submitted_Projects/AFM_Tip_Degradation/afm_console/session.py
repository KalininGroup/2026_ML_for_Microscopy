"""One acquisition. Only the twin has access to the sample and tip schedule."""

import base64
import io
import json
from dataclasses import dataclass, asdict
import math
from typing import Literal
import numpy as np
from simulator.surfaces import generate_surface, SURFACE_KINDS
from simulator.tips import sample_tip_schedule, CLASSES
from simulator.twin import simulate_scan, rescan_perpendicular, sample_confounders
from evaluation.harness import LineStream, _checked_step, _checked_outputs
from fortiches import Detector, TAU

N = 1024
LABELS = ("Clean", "Gradual wear", "Fracture", "Double tip", "Debris pickup")


@dataclass(frozen=True)
class Settings:
    sample: str
    fault: str
    pitch: int
    seed: int
    auto: bool
    tolerance: float

    def __post_init__(self):
        if self.sample not in SURFACE_KINDS or self.fault not in CLASSES:
            raise ValueError("Unknown surface or tip condition.")
        if (
            type(self.seed) != int
            or not 0 <= self.seed <= 2**31 - 1
            or type(self.pitch) != int
            or self.pitch not in (1, 5)
        ):
            raise ValueError("Invalid seed or pixel size.")
        if (
            type(self.auto) != bool
            or type(self.tolerance) not in (float, int)
            or not 0 < self.tolerance <= 100
        ):
            raise ValueError("Choose an RMS tolerance above 0 and up to 100 nm.")


class Twin:
    def __init__(self, cfg: Settings):
        self.pitch = cfg.pitch
        self.seed = cfg.seed
        self.surface = generate_surface(
            cfg.sample, seed=cfg.seed, pixel_size_nm=cfg.pitch
        )
        self.schedule, self.meta = sample_tip_schedule(
            cfg.fault, seed=cfg.seed, pixel_size_nm=cfg.pitch
        )
        self.noise = sample_confounders(cfg.seed)
        scan = simulate_scan(
            self.surface,
            self.schedule,
            cfg.pitch,
            seed=cfg.seed,
            confounders=self.noise,
        )
        self.stream = LineStream(scan["height_trace"], scan["height_retrace"])

    def perpendicular(self, line: int) -> np.ndarray:
        scan = rescan_perpendicular(
            self.surface,
            self.schedule,
            self.pitch,
            seed=self.seed + 1,
            after_line=line,
            confounders=self.noise,
        )
        return np.rot90(
            (scan["height_trace"] + scan["height_retrace"]) * 0.5, -1
        ).copy()


def discrepancy(prefix: np.ndarray, aligned: np.ndarray) -> float:
    if (
        aligned.shape != (N, N)
        or not 0 < len(prefix) <= N
        or prefix.shape != (len(prefix), N)
    ):
        raise ValueError("Invalid overlap.")
    diff = aligned[: len(prefix)].astype(float) - prefix
    rms = float(np.sqrt(np.mean((diff - np.median(diff)) ** 2)))
    if not math.isfinite(rms):
        raise ValueError("Non-finite diagnostic.")
    return rms


def raster(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4")).decode("ascii")


class Session:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.twin = Twin(cfg)
        self.detector = Detector(dict(pixel_size_nm=cfg.pitch))
        self.n = 0
        self.alert = None
        self.diagnostic = None
        self.rms = None
        self.images = np.empty((N, N), dtype="f")
        self.p = []
        self.classes = []
        self.log = []
        self.outputs = {}
        self.state = "running"
        self.note("Started 0° acquisition.")

    def note(self, message: str):
        self.log.append(dict(line=self.n - 1 if self.n else None, message=message))

    def advance(self):
        for _ in range(min(32, N - self.n)):
            y, a, b = self.twin.stream.next_line()
            if y != self.n:
                raise RuntimeError("Unexpected line index")
            p, c = _checked_step(self.detector.step(y, a, b), y)
            self.images[y] = (a + b) * 0.5
            self.n += 1
            self.p.append(p)
            self.classes.append(c)
            if self.alert is None and p >= TAU:
                self.alert = y
                self.note(f"First alert at line {y}.")
                if self.cfg.auto:
                    self.state = "diagnostic"
                    self.note("Requested a 90° scan at the current tip state.")
                    return
        if self.n == N:
            self.finish()

    def finish(self):
        self.outputs = _checked_outputs(self.detector.finalize(), (N, N))
        if not {"surface", "tip_radius_per_line"} <= self.outputs.keys():
            raise ValueError("Missing reconstruction.")
        self.state = "complete"
        self.note("Scan complete. Surface and radius reconstructed.")

    def step(self, action: Literal["next", "pause", "resume", "stop"]) -> dict:
        start = self.n
        sent = False
        if action == "next" and self.state == "running":
            self.advance()
        elif action == "next" and self.state == "diagnostic":
            self.diagnostic = self.twin.perpendicular(self.n - 1)
            sent = True
            self.rms = discrepancy(self.images[: self.n], self.diagnostic)
            suspend = self.rms > self.cfg.tolerance
            self.state = "paused" if suspend else "running"
            self.note(
                f"RMS {self.rms:.3f} nm. "
                + (
                    "Paused above tolerance."
                    if suspend
                    else "Within tolerance. Continue."
                )
            )
            if self.n == N:
                self.finish()
        elif action == "pause" and self.state == "running":
            self.state = "paused"
            self.note("Paused by operator.")
        elif action == "resume" and self.state == "paused":
            self.state = "running"
            self.note("Resumed by operator.")
        elif action == "stop" and self.state in ("running", "paused", "diagnostic"):
            self.state = "stopped"
            self.note("Stopped by operator. Partial data only.")
        else:
            raise ValueError("Action unavailable for this scan state.")
        return self.report(start, sent)

    def report(self, start: int, sent: bool = False) -> dict:
        label = None
        if self.alert is not None:
            label = LABELS[1 + int(np.argmax(self.classes[-1][1:]))]
        elif self.state == "complete":
            label = LABELS[0]
        result = dict(
            state=self.state,
            start=start,
            n=self.n,
            alert=self.alert,
            condition=label,
            rms=self.rms,
            image=raster(self.images[start : self.n, ::2]),
            scores=self.p[start:],
            log=self.log,
        )
        if sent:
            result["diagnostic"] = raster(self.diagnostic[::2, ::2])
        if self.state == "complete":
            result.update(
                surface=raster(self.outputs["surface"][::2, ::2]),
                radius=self.outputs["tip_radius_per_line"].tolist(),
                onset=int(self.twin.meta["onset_line"]),
                simulated=LABELS[int(self.twin.meta["degradation_class"])],
            )
        return result

    def export(self) -> bytes:
        if self.state not in ("complete", "stopped", "paused") or not self.n:
            raise ValueError("Pause or finish the scan first.")
        buf = io.BytesIO()
        data = dict(
            settings=json.dumps(asdict(self.cfg)),
            events=json.dumps(self.log),
            height_nm=self.images[: self.n],
            p_deg=self.p,
            class_probs=self.classes,
            threshold=TAU,
            alert=-1 if self.alert is None else self.alert,
            **self.outputs,
        )
        if self.diagnostic is not None:
            data.update(aligned_90_nm=self.diagnostic, rms_nm=self.rms)
        if self.state == "complete":
            data.update(simulated_onset=int(self.twin.meta["onset_line"]))
        np.savez(buf, **data)
        return buf.getvalue()
