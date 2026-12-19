"""Lumped-parameter thermal RC network and virtual holder-sensor model.

Scientific scope
----------------
Four lumped thermal nodes are used: heater/stage, sample+holder,
scanner/cantilever environment, and ambient enclosure.  All temperatures
in the state vector are *excess* temperatures in kelvin relative to the
configured ambient temperature.  The prescribed stage-heating programme is
an excess-temperature input, ``u(t) = T_programme(t) - T_ambient``, coupled
to the stage node through a thermostat/heat-supply conductance.

The state equation is linear and time invariant::

    C d(theta)/dt = -L theta + g_drive * u(t) * e_stage
    d(theta)/dt   = A theta + b u(t)

with symmetric positive-definite conductance matrix ``L`` and diagonal
positive capacitance matrix ``C``.  ``u(t)`` is continuous and piecewise
linear between programme waypoints, so the propagation over each knot
interval is computed *exactly* with a small augmented matrix exponential.
This is an illustrative, assumed-parameter model, not a calibrated
instrument model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import expm

REQUIRED_NODE_IDS: tuple[str, ...] = ("stage", "holder", "scanner", "ambient")
REQUIRED_COUPLINGS: tuple[str, ...] = (
    "drive_programme_to_stage",
    "stage_holder",
    "stage_scanner",
    "stage_ambient",
    "holder_scanner",
    "holder_ambient",
    "scanner_ambient",
    "ambient_to_environment",
)
INTERNAL_COUPLINGS: tuple[str, ...] = (
    "stage_holder",
    "stage_scanner",
    "stage_ambient",
    "holder_scanner",
    "holder_ambient",
    "scanner_ambient",
)


# ---------------------------------------------------------------------------
# Programme (thermal excitation only; no model parameters live here)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Programme:
    """Prescribed stage-heating programme: piecewise-linear temperature vs time."""

    name: str
    times_s: np.ndarray
    temperatures_C: np.ndarray
    hold_start_s: float
    hold_end_s: float
    phases: dict[str, tuple[float, float]] = field(default_factory=dict)
    description: str = ""
    source_path: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], source_path: str | None = None) -> "Programme":
        if "waypoints" not in cfg:
            raise ValueError("Programme config requires 'waypoints'.")
        wps = cfg["waypoints"]
        if not isinstance(wps, list) or len(wps) < 2:
            raise ValueError("Programme needs at least two waypoints.")
        times: list[float] = []
        temps: list[float] = []
        for k, wp in enumerate(wps):
            if "time_s" not in wp or "temperature_C" not in wp:
                raise ValueError(f"Waypoint {k} needs time_s and temperature_C.")
            t = float(wp["time_s"])
            temp = float(wp["temperature_C"])
            if not np.isfinite(t) or not np.isfinite(temp):
                raise ValueError(f"Non-finite waypoint {k}.")
            times.append(t)
            temps.append(temp)
        times_arr = np.asarray(times, dtype=float)
        temps_arr = np.asarray(temps, dtype=float)
        if times_arr[0] < 0:
            raise ValueError("Programme times must be non-negative.")
        if np.any(np.diff(times_arr) <= 0):
            raise ValueError("Programme waypoint times must be strictly increasing.")
        phases_raw = cfg.get("phases", [])
        phases: dict[str, tuple[float, float]] = {}
        for ph in phases_raw:
            phases[str(ph["name"])] = (float(ph["start_s"]), float(ph["end_s"]))
        if "hold" not in phases:
            # Fall back to longest constant-temperature run between waypoints.
            best = (times_arr[0], times_arr[0])
            best_dur = -1.0
            for k in range(len(times_arr) - 1):
                if abs(temps_arr[k + 1] - temps_arr[k]) < 1e-12:
                    dur = times_arr[k + 1] - times_arr[k]
                    if dur > best_dur:
                        best_dur = dur
                        best = (float(times_arr[k]), float(times_arr[k + 1]))
            if best_dur <= 0:
                raise ValueError("Programme needs a constant-temperature hold phase.")
            phases["hold"] = best
        hold_start, hold_end = phases["hold"]
        if hold_end <= hold_start:
            raise ValueError("Hold phase must have positive duration.")
        tol = 1e-9
        for label, t_phase in (("hold start", hold_start), ("hold end", hold_end)):
            if not np.any(np.isclose(times_arr, t_phase, atol=tol, rtol=0)):
                raise ValueError(f"{label} ({t_phase} s) is not a programme waypoint.")
        t_h0 = float(temps_arr[np.argmin(np.abs(times_arr - hold_start))])
        t_h1 = float(temps_arr[np.argmin(np.abs(times_arr - hold_end))])
        if abs(t_h0 - t_h1) > 1e-9:
            raise ValueError("Programme temperature is not constant across the declared hold.")
        name = str(cfg.get("name", "unnamed_programme"))
        description = str(cfg.get("description", ""))
        meta = {k: v for k, v in cfg.items() if k not in {"name", "description", "waypoints", "phases", "schema_version"}}
        return cls(
            name=name,
            times_s=times_arr,
            temperatures_C=temps_arr,
            hold_start_s=hold_start,
            hold_end_s=hold_end,
            phases=phases,
            description=description,
            source_path=source_path,
            meta=meta,
        )

    @property
    def t_start_s(self) -> float:
        return float(self.times_s[0])

    @property
    def t_end_s(self) -> float:
        return float(self.times_s[-1])

    @property
    def hold_duration_s(self) -> float:
        return float(self.hold_end_s - self.hold_start_s)

    def temperature_at(self, t: np.ndarray | float) -> np.ndarray:
        """Piecewise-linear temperature; endpoints are held constant outside the waypoint range."""
        return np.interp(np.asarray(t, dtype=float), self.times_s, self.temperatures_C)

    def excess_at(self, t: np.ndarray | float, ambient_C: float) -> np.ndarray:
        return self.temperature_at(t) - float(ambient_C)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "times_s": self.times_s.tolist(),
            "temperatures_C": self.temperatures_C.tolist(),
            "hold_start_s": self.hold_start_s,
            "hold_end_s": self.hold_end_s,
            "phases": [{"name": k, "start_s": v[0], "end_s": v[1]} for k, v in self.phases.items()],
            "source_path": self.source_path,
        }


# ---------------------------------------------------------------------------
# Thermal RC network
# ---------------------------------------------------------------------------
class ThermalRCNetwork:
    """Linear four-node RC thermal network with exact piecewise-linear propagation."""

    def __init__(
        self,
        node_ids: Sequence[str],
        capacitance_J_per_K: Sequence[float],
        conductance_W_per_K: Mapping[str, float],
        drive_conductance_W_per_K: float,
        ambient_leak_W_per_K: float,
        ambient_temperature_C: float,
    ) -> None:
        self.node_ids = tuple(str(n) for n in node_ids)
        if set(self.node_ids) != set(REQUIRED_NODE_IDS) or len(self.node_ids) != 4:
            raise ValueError(
                f"Expected exactly the four nodes {REQUIRED_NODE_IDS}; got {self.node_ids}."
            )
        self.index = {n: i for i, n in enumerate(self.node_ids)}
        self.n = len(self.node_ids)
        self.ambient_temperature_C = float(ambient_temperature_C)
        self.capacitance_J_per_K = np.asarray(capacitance_J_per_K, dtype=float)
        if self.capacitance_J_per_K.shape != (self.n,) or np.any(self.capacitance_J_per_K <= 0):
            raise ValueError("All node capacitances must be positive.")
        self.conductance_W_per_K = {k: float(v) for k, v in conductance_W_per_K.items()}
        missing = [k for k in INTERNAL_COUPLINGS if k not in self.conductance_W_per_K]
        if missing:
            raise ValueError(f"Missing internal conductances: {missing}")
        for k, v in self.conductance_W_per_K.items():
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"Conductance {k} must be finite and non-negative.")
        if not np.isfinite(drive_conductance_W_per_K) or drive_conductance_W_per_K <= 0:
            raise ValueError("drive_programme_to_stage must be finite and positive.")
        if not np.isfinite(ambient_leak_W_per_K) or ambient_leak_W_per_K <= 0:
            raise ValueError("ambient_to_environment must be finite and positive.")
        self.drive_G = float(drive_conductance_W_per_K)
        self.ambient_leak_G = float(ambient_leak_W_per_K)

        # Symmetric conductance matrix L and input vector g.
        L = np.zeros((self.n, self.n), dtype=float)
        pairs = (
            ("stage_holder", "stage", "holder"),
            ("stage_scanner", "stage", "scanner"),
            ("stage_ambient", "stage", "ambient"),
            ("holder_scanner", "holder", "scanner"),
            ("holder_ambient", "holder", "ambient"),
            ("scanner_ambient", "scanner", "ambient"),
        )
        for key, a, b in pairs:
            g = self.conductance_W_per_K[key]
            ia, ib = self.index[a], self.index[b]
            L[ia, ia] += g
            L[ib, ib] += g
            L[ia, ib] -= g
            L[ib, ia] -= g
        # Heater drive and ambient-environment leak are shunts to ideal sources.
        L[self.index["stage"], self.index["stage"]] += self.drive_G
        L[self.index["ambient"], self.index["ambient"]] += self.ambient_leak_G
        self.L = L
        self.C = np.diag(self.capacitance_J_per_K)
        self.C_inv = np.diag(1.0 / self.capacitance_J_per_K)
        self.A = -self.C_inv @ self.L
        self.b = np.zeros(self.n, dtype=float)
        self.b[self.index["stage"]] = self.drive_G / self.capacitance_J_per_K[self.index["stage"]]
        self._transition_cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        # Stability / physical sanity checks.
        eigvals = np.linalg.eigvals(self.A)
        if np.any(eigvals.real >= 0):
            raise ValueError("Thermal network is not strictly stable (non-negative eigenvalue).")
        self.eigenvalues = np.sort(eigvals.real)
        self.time_constants_s = -1.0 / self.eigenvalues  # ascending eigenvalue -> descending tau
        self.time_constants_s = np.sort(self.time_constants_s)

    @classmethod
    def from_config(cls, model_cfg: Mapping[str, Any]) -> "ThermalRCNetwork":
        nodes = model_cfg.get("nodes", [])
        if not isinstance(nodes, list) or len(nodes) != 4:
            raise ValueError("model config needs a 'nodes' list with four entries.")
        node_ids = []
        caps = []
        for node in nodes:
            if "id" not in node or "capacitance_J_per_K" not in node:
                raise ValueError("Each node needs 'id' and 'capacitance_J_per_K'.")
            node_ids.append(str(node["id"]))
            caps.append(float(node["capacitance_J_per_K"]))
        cond = model_cfg.get("conductances_W_per_K", {})
        missing = [k for k in REQUIRED_COUPLINGS if k not in cond]
        if missing:
            raise ValueError(f"Missing conductances in model config: {missing}")
        drive = float(cond["drive_programme_to_stage"])
        env_leak = float(cond["ambient_to_environment"])
        coupling = {k: float(v) for k, v in cond.items() if k not in {"drive_programme_to_stage", "ambient_to_environment"}}
        ambient = float(model_cfg.get("ambient_temperature_C", 25.0))
        return cls(node_ids, caps, coupling, drive, env_leak, ambient)

    def steady_state_excess(self, programme_excess: float) -> np.ndarray:
        """Exact equilibrium excess temperature for a constant programme input."""
        rhs = np.zeros(self.n, dtype=float)
        rhs[self.index["stage"]] = self.drive_G * float(programme_excess)
        theta_ss = np.linalg.solve(self.L, rhs)
        if np.any(theta_ss < -1e-12):
            raise ValueError("Steady-state excess temperature is negative; check inputs.")
        return theta_ss

    def equilibrium_temperature_C(self, programme_temperature_C: float) -> float:
        """Common equilibrium node temperature for a constant programme temperature."""
        th = self.steady_state_excess(float(programme_temperature_C) - self.ambient_temperature_C)
        return float(self.ambient_temperature_C + th[self.index["holder"]])

    def derivative(self, theta: np.ndarray, programme_excess: np.ndarray | float) -> np.ndarray:
        """Time derivative d(theta)/dt at a given state and programme excess input."""
        th = np.asarray(theta, dtype=float)
        u = np.asarray(programme_excess, dtype=float)
        if th.shape[-1] != self.n:
            raise ValueError(f"Last axis of theta must have length {self.n}.")
        # Broadcast: A @ th for 1-D or (..., n).
        homogeneous = th @ self.A.T
        return homogeneous + u[..., None] * self.b

    def _transition(self, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (exp(Ah), f0(h), f1(h)) for exact linear-input propagation.

        For u(t+s) = u0 + m*s on [0, h]:
            theta(t+h) = E theta(t) + f0 u0 + f1 m.
        """
        key = round(float(h), 12)
        cached = self._transition_cache.get(key)
        if cached is not None:
            return cached
        if key <= 0.0:
            mats = (np.eye(self.n), np.zeros(self.n), np.zeros(self.n))
            self._transition_cache[key] = mats
            return mats
        n = self.n
        aug = np.zeros((n + 2, n + 2), dtype=float)
        aug[:n, :n] = self.A
        aug[:n, n] = self.b
        aug[n, n + 1] = 1.0
        full = expm(aug * key)
        E = full[:n, :n].copy()
        f0 = full[:n, n].copy()
        f1 = full[:n, n + 1].copy()
        mats = (E, f0, f1)
        self._transition_cache[key] = mats
        return mats

    def propagate(
        self,
        times: Sequence[float] | np.ndarray,
        programme: Programme,
        initial_excess: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute excess temperatures at arbitrary non-decreasing/unsorted times.

        The state starts at rest (zero excess) at the programme's first waypoint
        time, ``t0 = programme.times_s[0]``.  Requested times must be >= t0.
        The propagation is exact for the continuous piecewise-linear programme,
        so inserting arbitrary output times does not change the state at a
        common time (apart from round-off).
        """
        req = np.asarray(times, dtype=float)
        scalar_input = req.ndim == 0
        req = np.atleast_1d(req).ravel()
        if req.size == 0:
            return np.empty((0, self.n), dtype=float)
        if not np.all(np.isfinite(req)):
            raise ValueError("Requested times must be finite.")
        t0 = programme.t_start_s
        if np.min(req) < t0 - 1e-9:
            raise ValueError(f"Requested time {np.min(req)} precedes programme start {t0}.")
        if initial_excess is None:
            theta0 = np.zeros(self.n, dtype=float)
        else:
            theta0 = np.asarray(initial_excess, dtype=float).reshape(self.n).copy()

        unique_times, inverse = np.unique(req, return_inverse=True)
        unique_times = np.maximum(unique_times, t0)
        t_end = float(unique_times[-1])

        # Knots: requested times, programme corners inside the horizon, and t0.
        interior_corners = programme.times_s[(programme.times_s > t0) & (programme.times_s <= t_end)]
        knots = np.unique(np.concatenate(([t0], unique_times, interior_corners)))
        knots = knots[(knots >= t0) & (knots <= t_end + 1e-12)]

        states = np.empty((knots.size, self.n), dtype=float)
        theta = theta0
        states[0] = theta
        # Vectorised input at all knots avoids 2*np.interp Python calls per interval.
        u_knots = np.asarray(programme.excess_at(knots, self.ambient_temperature_C), dtype=float)
        transition = self._transition
        for k in range(knots.size - 1):
            a = float(knots[k])
            b = float(knots[k + 1])
            h = b - a
            if h <= 0:
                states[k + 1] = theta
                continue
            u_a = float(u_knots[k])
            u_b = float(u_knots[k + 1])
            # For a linear input on the interval, slope*m is integrated exactly by f1.
            slope = (u_b - u_a) / h
            E, f0, f1 = transition(h)
            theta = E @ theta + f0 * u_a + f1 * slope
            states[k + 1] = theta

        idx = np.searchsorted(knots, unique_times)
        states_unique = states[idx]
        result = states_unique[inverse]
        return result[0] if scalar_input else result


# ---------------------------------------------------------------------------
# Virtual temperature sensors on the sample holder
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SensorChannel:
    id: str
    label: str
    weights: np.ndarray
    noise_sigma_C: float
    noise_ar1_rho: float
    seed: int
    placement: str = ""

    def as_dict(self, node_ids: Sequence[str]) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "placement": self.placement,
            "weights": {n: float(w) for n, w in zip(node_ids, self.weights)},
            "noise_sigma_C": self.noise_sigma_C,
            "noise_ar1_rho": self.noise_ar1_rho,
            "seed": self.seed,
        }


class SensorBank:
    """Up to four virtual holder-temperature sensors with additive AR(1) noise.

    A channel reads a convex combination of the node temperatures::

        y_k(t_m) = T_ambient + sum_n w_kn * theta_n(t_m) + e_km

    where ``e_km`` is a stationary zero-mean AR(1) process::

        e_0 ~ N(0, sigma^2)
        e_m = rho e_{m-1} + sigma sqrt(1 - rho^2) eps_m,  eps_m ~ N(0, 1)

    so its stationary standard deviation is ``sigma`` and lag-1 correlation
    is ``rho``.  Sensor noise is added only at readout: it never feeds back
    into the thermal states or the tip-sample displacement.
    """

    def __init__(self, channels: Sequence[SensorChannel], node_ids: Sequence[str],
                 ambient_temperature_C: float, sample_interval_s: float) -> None:
        self.channels = tuple(channels)
        self.node_ids = tuple(node_ids)
        self.ambient_temperature_C = float(ambient_temperature_C)
        self.sample_interval_s = float(sample_interval_s)
        if not (1 <= len(self.channels) <= 4):
            raise ValueError("SensorBank supports one to four channels on the sample holder.")
        if not np.isfinite(self.sample_interval_s) or self.sample_interval_s <= 0:
            raise ValueError("Sensor sample_interval_s must be positive.")
        for ch in self.channels:
            if ch.weights.shape != (len(self.node_ids),):
                raise ValueError(f"Sensor {ch.id}: weights must match the four nodes.")
            if np.any(ch.weights < 0) or abs(float(np.sum(ch.weights)) - 1.0) > 1e-9:
                raise ValueError(f"Sensor {ch.id}: weights must be non-negative and sum to 1.")
            if ch.noise_sigma_C < 0 or not np.isfinite(ch.noise_sigma_C):
                raise ValueError(f"Sensor {ch.id}: noise_sigma_C must be finite and >= 0.")
            if not (0.0 <= ch.noise_ar1_rho < 1.0):
                raise ValueError(f"Sensor {ch.id}: noise_ar1_rho must lie in [0, 1).")

    @classmethod
    def from_config(cls, model_cfg: Mapping[str, Any], node_ids: Sequence[str],
                    ambient_temperature_C: float) -> "SensorBank":
        sensor_cfg = model_cfg.get("sensors", {})
        raw_channels = sensor_cfg.get("channels", [])
        channels: list[SensorChannel] = []
        for raw in raw_channels:
            weights_map = raw.get("weights", {})
            missing = [n for n in node_ids if n not in weights_map]
            if missing:
                raise ValueError(f"Sensor {raw.get('id', '?')} missing weights for nodes {missing}.")
            weights = np.asarray([float(weights_map[n]) for n in node_ids], dtype=float)
            channels.append(
                SensorChannel(
                    id=str(raw["id"]),
                    label=str(raw.get("label", raw["id"])),
                    weights=weights,
                    noise_sigma_C=float(raw.get("noise_sigma_C", 0.0)),
                    noise_ar1_rho=float(raw.get("noise_ar1_rho", 0.0)),
                    seed=int(raw.get("seed", 0)),
                    placement=str(raw.get("placement", "")),
                )
            )
        interval = float(sensor_cfg.get("sample_interval_s", 1.0))
        return cls(channels, node_ids, ambient_temperature_C, interval)

    def sampling_times(self, t_start_s: float, t_end_s: float) -> np.ndarray:
        n = int(np.floor((t_end_s - t_start_s) / self.sample_interval_s + 1e-9)) + 1
        times = t_start_s + np.arange(n, dtype=float) * self.sample_interval_s
        return times[times <= t_end_s + 1e-9]

    @staticmethod
    def _ar1_noise(n: int, sigma: float, rho: float, rng: np.random.Generator) -> np.ndarray:
        if n <= 0:
            return np.empty(0, dtype=float)
        if sigma == 0.0:
            return np.zeros(n, dtype=float)
        eps = rng.standard_normal(n)
        out = np.empty(n, dtype=float)
        out[0] = sigma * eps[0]
        innov_scale = sigma * np.sqrt(max(0.0, 1.0 - rho * rho))
        for m in range(1, n):
            out[m] = rho * out[m - 1] + innov_scale * eps[m]
        return out

    def simulate(self, times_s: np.ndarray, theta_excess: np.ndarray) -> dict[str, Any]:
        """Evaluate all virtual channels at ``times_s`` (seconds)."""
        times = np.asarray(times_s, dtype=float).ravel()
        theta = np.asarray(theta_excess, dtype=float)
        if theta.ndim != 2 or theta.shape[1] != len(self.node_ids) or theta.shape[0] != times.size:
            raise ValueError("theta_excess must have shape (len(times_s), n_nodes).")
        channels_out = []
        for ch in self.channels:
            rng = np.random.default_rng(ch.seed)
            noise = self._ar1_noise(times.size, ch.noise_sigma_C, ch.noise_ar1_rho, rng)
            model_noise_free = self.ambient_temperature_C + theta @ ch.weights
            channels_out.append(
                {
                    "id": ch.id,
                    "label": ch.label,
                    "placement": ch.placement,
                    "weights": {n: float(w) for n, w in zip(self.node_ids, ch.weights)},
                    "noise_sigma_C": ch.noise_sigma_C,
                    "noise_ar1_rho": ch.noise_ar1_rho,
                    "seed": ch.seed,
                    "temperature_model_C": model_noise_free,
                    "noise_C": noise,
                    "temperature_observed_C": model_noise_free + noise,
                }
            )
        return {"time_s": times, "channels": channels_out}

    def as_dict(self) -> dict[str, Any]:
        return {
            "sample_interval_s": self.sample_interval_s,
            "noise_model": "stationary AR(1), zero-mean additive readout noise",
            "channels": [ch.as_dict(self.node_ids) for ch in self.channels],
        }
