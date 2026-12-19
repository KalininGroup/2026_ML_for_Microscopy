"""Algorithm-independent Gymnasium environment for a configurable C/Si graphene specimen."""

from copy import deepcopy
from collections import UserDict
from dataclasses import replace
import gymnasium as gym
import numpy as np

from atomfab_gym.physics.geometry import masses
from .actions import decode_force
from atomfab_gym.physics.atomic_motion import AtomicMotion
from .goals import FabricationGoal, goal_metrics
from atomfab_gym.physics.guided_exchange import tilted_path
from atomfab_gym.physics.impact_motion import recoil_schedule, apply_recorded_impulse
from atomfab_gym.evaluation.provenance import (
    BEAM_MODES, HYBRID_MODES, INTERACTING, LEDGER_KEYS, RATE_MODES, backend_capabilities, frame_dynamics,
)
from atomfab_gym.physics.probe import beam_coordinates, unit_axis
from .observations import ObservationModel
from .research_config import FabricationConfig
from atomfab_gym.evaluation.structural_analysis import analyze, changes, classify_endpoint, defect_atoms, sheet_translation, ActionIntegrity
from .lattice import Lattice


_UNSUPPORTED_EVENTS = {
    "unsupported collision response", "unsupported experimental action", "experimental realization failed",
    "unsupported Putting Dune action", "Putting Dune realization failed",
    "unsupported literature action", "literature realization failed",
}
_EXCHANGE_LABELS = {
    **dict.fromkeys(HYBRID_MODES, "Rate-sampled exchange with atomistic relaxation"),
    "literature_beam_v1": "verified literature-rate product",
    "putting_dune": "verified prior-sampled product",
    "beam_surrogate": "surrogate verified product",
    "experimental_stem": "verified experimental-model product",
}


class AtomicFabricationEnv(gym.Env):
    metadata = {"render_modes": ["plotly"], "render_fps": 12}

    def __init__(self, config=None, goals=None, render_mode=None):
        self.config = (
            FabricationConfig.from_dict(config)
            if isinstance(config, dict)
            else config or FabricationConfig()
        )
        c = self.config
        if render_mode not in (None, "plotly"):
            raise ValueError("Unsupported render mode")
        self.render_mode = render_mode
        self.record = c.record or render_mode == "plotly"
        self.mode = c.mode
        self.capabilities = backend_capabilities(c)
        if self.mode == "beam_surrogate":
            from atomfab_gym.simulation.beam_transition_model import BeamTransitionModel
            self.beam_model = BeamTransitionModel()
        if self.mode == "experimental_stem":
            from atomfab_gym.simulation.experimental_stem_backend import ExperimentalSTEM
            self.stem_model = ExperimentalSTEM(c.stem_model_path)
        spec = c.specimen
        self.lattice = Lattice(spec.nx, spec.ny, bond=spec.bond_A, vacuum=spec.vacuum_A, pbc=c.motion.pbc)
        self.aims = np.concatenate((self.lattice.positions, np.array(c.aim_points).reshape(-1, 3)))
        n = len(self.lattice.ids)
        if any(not isinstance(i, (int, np.integer)) or not 0 <= i < n for i in c.sensitive_sites):
            raise ValueError("Synthetic rate overrides require valid site IDs")
        if c.relative_beam is not None:
            beam = c.relative_beam
            self.action_space = gym.spaces.Dict(dict(
                atom_id=gym.spaces.Discrete(n),
                offset_A=gym.spaces.Box(-beam.max_offset_A, beam.max_offset_A, (2,), np.float64),
                dwell_s=gym.spaces.Box(*map(float, beam.dwell_bounds_s), shape=(), dtype=np.float64),
            ))
        elif self.mode == "unbiased_md":
            self.action_space = gym.spaces.Discrete(1)
        elif self.mode == "direct_force":
            self.action_space = gym.spaces.Box(-1.0, 1.0, (6,), dtype=np.float32)
        else:
            nd = len(c.motion.directions) if self.mode == "impact_motion" or c.beam_control == "agent" else 1
            self.action_space = gym.spaces.MultiDiscrete([n, len(self.aims), len(c.dose_levels), nd])
        self.obs_model = ObservationModel(c, n)
        self.observation_space = self.obs_model.space
        self.default_goals = goals
        self._done = True
        self.frames = []

    def reset(self, *, seed=None, options=None):
        self.last_observation = None
        super().reset(seed=seed)
        self._done = True
        if seed is not None:
            self.action_space.seed(seed)
        options = options or {}
        if self.mode in LEDGER_KEYS:
            self.beam_keV = float(options.get("beam_keV", self.config.motion.beam_keV))
            if not np.isfinite(self.beam_keV) or self.beam_keV <= 0:
                raise ValueError("Positive finite beam energy required")
        c = self.config
        spec = c.specimen
        l = self.lattice
        n = len(l.ids)
        self.sensor_rng = np.random.default_rng(int(self.np_random.integers(2**63)))
        if spec.random_si_count is not None and "si_sites" not in options:
            if type(spec.random_si_count) is not int or not 0 <= spec.random_si_count <= n:
                raise ValueError("Invalid random Si count")
            silicon = self.np_random.choice(n, spec.random_si_count, replace=False)
        else:
            silicon = options.get("si_sites", spec.si_sites)
        if any(type(i) not in (int, np.int32, np.int64) or not 0 <= i < n for i in silicon) or len(
            set(silicon)
        ) != len(silicon):
            raise ValueError("Supply distinct in-range Si site IDs")
        x = np.asarray(
            options.get("coordinates", spec.coordinates if spec.coordinates is not None else l.positions),
            float,
        ).copy()
        if x.shape != (n, 3) or not np.isfinite(x).all():
            raise ValueError("Coordinates must match the reference cell")
        declared = options.get("reference_sites", spec.reference_sites)
        if declared is None:
            reference = np.argmin(np.sum(l.delta(x[:, None] - l.positions)[:, :, :2] ** 2, axis=2), axis=1)
            if len(np.unique(reference)) != n:
                raise ValueError("Supply reference_sites for distorted MD configurations")
        else:
            reference = np.asarray(declared)
            if (
                reference.dtype.kind not in "iu"
                or reference.shape != (n,)
                or not np.array_equal(np.sort(reference), l.ids)
            ):
                raise ValueError("reference_sites must map each atom to one distinct original lattice site")
        self.species = np.where(np.isin(reference, silicon), 14, 6)
        self.mass = masses(self.species)
        self.mass.flags.writeable = self.species.flags.writeable = False
        if "coordinates" not in options and spec.coordinates is None and self.mode != "fast":
            x[self.species == 14, 2] += 0.6 * c.motion.initial_buckling_sign
        vel = options.get("velocities", spec.velocities)
        if self.mode == "fast" and vel is not None and np.any(vel):
            raise ValueError("Fast endpoints must be stationary")
        self.engine = AtomicMotion(
            x,
            self.species,
            l.box,
            replace(c.motion, stride=1),
            int(self.np_random.integers(2**31)),
            relax=spec.relax and self.mode != "fast",
            velocities=vel,
        )
        self.md = self.engine.snapshot()
        self.initial = self.md.copy()
        self.structure = self._structure_at(self.md["unwrapped"])
        if self.structure.collision:
            raise ValueError("Starting geometry contains an atomic collision")
        if declared is None or self.mode in ("fast", "guided_motion", *LEDGER_KEYS):
            if not self.structure.intact or not np.array_equal(self.structure.site, reference):
                raise ValueError("Starting geometry must resolve to its intact graphene reference graph")
        self.initial_sites = reference.copy()
        self.reference_graph = l.adj[np.ix_(reference, reference)]
        self.last_intact_graph = self.reference_graph
        self.initial_si = tuple(map(int, self.initial_sites[self.species == 14]))
        raw = options.get("goals", self.default_goals)
        if raw is None:
            if self.mode == "unbiased_md":
                raw = FabricationGoal(
                    min_time_fs=c.md_steps * c.motion.dt_fs * c.episode_steps,
                    maintain=self.structure.intact,
                )
            elif len(self.initial_si):
                si = self.initial_si[0]
                dest = next((int(i) for i in l.neighbors[si] if i not in self.initial_si), None)
                if dest is None:
                    raise ValueError("Supply a goal for this dopant configuration")
                raw = FabricationGoal(name="one hop", si_sites=(dest, *self.initial_si[1:]))
            else:
                raise ValueError("Supply a geometry goal for a carbon-only sheet")
        raw = (raw,) if isinstance(raw, (FabricationGoal, dict)) else raw
        self.goals = tuple(
            g if isinstance(g, FabricationGoal) else FabricationGoal.from_dict(g) for g in raw
        )
        if not 1 <= len(self.goals) <= c.goal_capacity:
            raise ValueError("Goal count exceeds configured observation capacity")
        bound = (
            min(c.episode_steps, c.exposure_budget // min(c.dose_levels))
            if self.mode in ("guided_motion", "fast", "beam_surrogate", "experimental_stem")
            else n * n
        )
        self.feasibility = [g.validate(l, self.species, reference, bound) for g in self.goals]
        if self.mode in LEDGER_KEYS and any(g.min_time_fs or g.maintain for g in self.goals):
            raise ValueError("Continuous-time stability objectives require an MD backend")
        if self.mode == "fast" and any(
            g.min_time_fs or g.buckling or g.positions or g.offsets for g in self.goals
        ):
            raise ValueError("Choose an MD mode for time, displacement or buckling objectives")
        if self.mode == "unbiased_md" and any(
            g.min_time_fs > c.episode_steps * c.md_steps * c.motion.dt_fs + 1e-9 for g in self.goals
        ):
            raise ValueError("Minimum time exceeds the passive MD episode horizon")
        protections = [(set(g.protected_atoms), set(g.protected_sites)) for g in self.goals]
        if any(pair != protections[0] for pair in protections):
            raise ValueError("Equivalent goals must share protection constraints")
        self.locked = np.isin(l.ids, list(protections[0][0])) | np.isin(reference, list(protections[0][1]))
        self.graph_hops = l.graph(tuple(l.ids[~np.isin(l.ids, reference[self.locked])]))
        self.goal_channels = self.obs_model.encode_goals(self)
        if c.observation == "image":
            self.cross_sections = c.camera.cross_sections(c.motion.beam_keV, self.mass, self.species)
        self.history = np.zeros((c.history_length, 9))
        self.selected = int(np.where(self.species == 14)[0][0]) if np.any(self.species == 14) else 0
        self.modeled_knock_on = 0
        if self.mode in HYBRID_MODES:
            self.terminal_damage_product = None
        self.steps = self.exposure = self.damage = self.synthetic_damage = 0
        self.total_reward = self.work = self.impulse_work = self.effort = 0.0
        self.energy_transfers = (None if self.mode in ("fast", *LEDGER_KEYS) else
                                 dict(bath_heat_eV=0.0, guide_protocol_eV=0.0, direct_work_eV=0.0))
        self.damaged = self._damaged_atoms()
        self.frames = []
        self.steps_md = 0
        self.commands = []
        self.metrics = self._metrics(self.structure, self.md)
        if (c.reward_profile == "progress_v1" or c.observation == "compact") and any(
                g.si_sites is None for g in self.goals):
            raise ValueError("Policy progress and compact observations require substitutional Si goals")
        self.progress_anchor = min(m["hops"] for m in self.metrics)
        if any(m["satisfied"] for m in self.metrics):
            raise ValueError("Initial specimen already satisfies the goal")
        self.maintained = np.array([self._geometry_ok(g, self.structure, self.md) for g in self.goals])
        if any(g.maintain and not ok for g, ok in zip(self.goals, self.maintained)):
            raise ValueError("A continuously maintained constraint must hold in the initial specimen")
        self._done = False
        self.last_event = "initial"
        self._append(self.md, "initial", None, np.zeros_like(x))
        self.last_observation = self.obs_model.observe(self)
        return self.last_observation, self._info(False)

    def _site_shift(self, xyz):
        policy = self.config.site_registration
        if policy == "lattice" or (policy == "auto" and self.mode in ("impact_motion", "unbiased_md", "beam_surrogate")):
            return sheet_translation(self.lattice, xyz, self.initial["unwrapped"], self.species)
        return None

    def _structure_at(self, xyz, reference=None):
        return analyze(self.lattice, xyz, self.species, reference, site_shift=self._site_shift(xyz))

    def _damaged_atoms(self):
        return defect_atoms(self.lattice, self.structure, self.initial_sites, self.last_intact_graph)

    def _metrics(self, s, md):
        return [
            goal_metrics(
                g,
                self.lattice,
                self.species,
                self.initial_sites,
                self.initial["unwrapped"],
                s,
                md,
                self.graph_hops,
            )
            for g in self.goals
        ]

    def _geometry_ok(self, goal, structure, md):
        gate = dict(md, time_fs=max(md["time_fs"], goal.min_time_fs))
        return goal_metrics(
            goal,
            self.lattice,
            self.species,
            self.initial_sites,
            self.initial["unwrapped"],
            structure,
            gate,
            self.graph_hops,
        )["satisfied"]

    @property
    def damage_used(self):
        return self.damage + self.synthetic_damage + self.modeled_knock_on

    def energy_balance(self):
        """Cumulative first-law diagnostics in eV, positive for energy entering the atoms."""
        if self.mode in RATE_MODES:
            return {"scope": "rate-sampled product minima and unbiased verification holds"}
        if self.mode == "putting_dune":
            return {"scope":"sampled lattice jumps and minimized endpoint energies"}
        if self.mode == "experimental_stem":
            return {"scope":"experimentally conditioned endpoint; no integrated impact path"}
        if self.mode == "beam_surrogate":
            return {"scope":"surrogate endpoint; no integrated MD path"}
        if self.energy_transfers is None:
            return {"scope": "synthetic" if self.mode == "fast" else "prior_transfers_unrecorded"}
        physical = (self.md["potential_eV"] - self.initial["potential_eV"]) + (
            self.md["kinetic_eV"] - self.initial["kinetic_eV"]
        )
        bias = self.md["guiding_eV"] - self.initial["guiding_eV"]
        q = self.energy_transfers["bath_heat_eV"]
        direct = self.energy_transfers["direct_work_eV"]
        protocol = self.energy_transfers["guide_protocol_eV"]
        return dict(
            scope="atomistic",
            **self.energy_transfers,
            impulse_work_eV=self.impulse_work,
            guide_force_work_eV=self.work - direct,
            physical_change_eV=physical,
            guide_energy_change_eV=bias,
            physical_residual_eV=physical - self.work - self.impulse_work - q,
            extended_residual_eV=physical + bias - direct - protocol - self.impulse_work - q,
        )

    def _append(self, md, phase, command, force, structure=None):
        if not self.record:
            return
        structure = structure or self._structure_at(md["unwrapped"])
        self.frames.append(
            dict(
                **{k: v for k, v in md.items() if k not in ("phase", "transfers_eV")},
                phase=phase,
                dynamics=frame_dynamics(self.mode, phase),
                displacement=md["unwrapped"] - self.initial["unwrapped"],
                control_forces=force.copy(),
                action=self.steps,
                command=deepcopy(command),
                coordination=structure.coordination.copy(),
                site_of_atom=structure.site.copy(),
                external_work_eV=self.work,
                impulse_work_eV=self.impulse_work,
                energy_balance=self.energy_balance(),
                event="in progress",
                reward=0.0,
                success=False,
            )
        )

    def _info(self, success):
        info = dict(
            mode=self.mode,
            event=self.last_event,
            steps=self.steps,
            exposure=self.exposure,
            damage_used=self.damage_used,
            time_fs=self.md["time_fs"],
            success=bool(success),
        )
        if self.mode in RATE_MODES:
            from atomfab_gym.simulation.literature_backend import applicability
            reason = applicability(self)
            info.update(literature_applicability_reason=reason, modeled_knock_on_events=self.modeled_knock_on)
        if self.mode == "impact_motion":
            info["force_backend"] = self.config.motion.potential
        if self.mode == "putting_dune":
            from atomfab_gym.simulation.putting_dune_adapter import REVISION
            info.update(backend_version=REVISION, rate_source=self.config.dune_release,
                        rate_model=self.config.dune_prior if self.config.dune_release=="prior" else None,
                        beam_energy_keV=self.beam_keV)
        if self.mode == "experimental_stem":
            info.update(backend_version=self.stem_model.version, model_released=self.stem_model.released,
                        beam_energy_keV=self.beam_keV)
        if self.mode == "beam_surrogate":
            info.update(backend_version=self.beam_model.version, beam_energy_keV=self.beam_keV)
        # Image agents can use the raster and the public command log. A geometry-derived
        # mask, exact atom locations or latent scattering draws would be privileged data.
        if self.config.observation != "image":
            info.update(damage_events=self.damage, synthetic_damage_events=self.synthetic_damage)
            shift = self._site_shift(self.md["unwrapped"])
            info["site_registration"] = "laboratory" if shift is None else "lattice"
            if shift is not None:
                info["sheet_translation_xy_A"] = shift[:2].tolist()
                lab = analyze(self.lattice, self.md["unwrapped"], self.species)
                info["lab_invalid_assignment_ids"] = np.flatnonzero(lab.site < 0).tolist()
            info["feasible"] = self.feasibility
            info["goal_metrics"] = [m.copy() for m in self.metrics]
            info.update(selected_action={}, termination_reason=None,
                        diagnostics=dict(potential_eV=self.md["potential_eV"], kinetic_eV=self.md["kinetic_eV"],
                                         guiding_eV=self.md["guiding_eV"],
                                         max_force_eV_A=float(np.linalg.norm(self.md["forces"], axis=1).max())),
                        exchange_success=False, topology_valid=bool(self.structure.intact and not self.structure.collision),
                        structural_damage=bool(self.damaged and self.mode != "fast"), goal_complete=bool(success),
                        numerically_stable=True, structural_event={})
        else:
            info.update(selected_action={}, termination_reason=None, diagnostics=None, structural_event=None,
                        exchange_success=None, topology_valid=None, structural_damage=None,
                        goal_complete=bool(success), numerically_stable=None)
        if self.config.relative_beam is not None:
            info["remaining_dwell_s"] = max(0., self.config.exposure_budget - self.exposure) * self.config.probe.dwell_s_per_unit
            if self.config.observation != "image":
                info["anchor_mask"] = self.legal_action_mask()
                if self.mode in RATE_MODES:
                    ids = np.flatnonzero(self.species == 14)
                    supported = self.structure.graph[ids].any(axis=0)
                    if self.mode == INTERACTING:
                        supported &= self.species == 6
                    applicable = info["literature_applicability_reason"] is None
                    info["model_anchor_mask"] = supported & info["anchor_mask"] & applicable
        return info

    def legal_action_mask(self):
        if self.config.observation == "image":
            raise ValueError("Use raster observations without a privileged legality mask")
        if self.mode == "direct_force" or self.config.relative_beam is not None:
            return ~self.locked & (not self._done)
        return self._mask()

    def _affordable_doses(self):
        return np.asarray(self.config.dose_levels) <= self.config.exposure_budget - self.exposure

    def _mask(self):
        if self.mode == "unbiased_md":
            return np.array([not self._done])
        n = len(self.species)
        s = self.structure
        if self.mode == "impact_motion":
            # Each physical focus has a unique nominal target. The sampled probe
            # can scatter from any illuminated atom, including its neighbors.
            possible = np.zeros((n, len(self.aims), len(self.config.motion.directions)), bool)
            delta = self.md["positions"][:, None] - self.aims
            for i, direction in enumerate(self.config.motion.directions):
                axis = direction
                if self.config.motion.recoil_eV is not None:
                    # A controlled kick names a site occupant; its direction is the
                    # impulse vector, independently of how that site is addressed.
                    axis = np.array([0., 0., 1.])
                _, transverse = beam_coordinates(delta, axis, self.lattice.box, self.lattice.pbc)
                nearest = np.argmin(np.sum(transverse**2, axis=2), axis=0)
                possible[nearest, np.arange(len(self.aims)), i] = True
            possible[self.locked] = False
            possible[:, self.initial_sites[self.locked]] = False
        else:
            possible = np.zeros((n, len(self.aims)), bool)
            if s.intact:
                inv = np.argsort(s.site)
                possible[:, :n] = (
                    self.lattice.adj[s.site] & (self.species == 14)[:, None] & (self.species[inv] == 6)[None, :]
                )
                possible[self.locked] = False
                possible[:, s.site[self.locked]] = False
                if self.mode == "guided_motion":
                    possible[s.coordination != 3] = False
            possible = np.broadcast_to(possible[:, :, None], (*possible.shape, self.action_space.nvec[3]))
        return possible[:, :, None, :] & self._affordable_doses()[None, None, :, None] & (not self._done)

    def is_relative_beam_action_legal(self, action):
        """Check the whole command, including its displaced focus, without drawing an event."""
        if self.config.relative_beam is None or self.config.observation == "image":
            raise ValueError("Requires the observable relative-beam interface")
        if self._done:
            return False
        try:
            self._decode(action)
        except (ValueError, TypeError, IndexError, OverflowError):
            return False
        return True

    def _decode(self, action):
        c = self.config
        if c.relative_beam is not None:
            if not isinstance(action, dict) or isinstance(action.get("atom_id"), (bool, np.bool_)) or not self.action_space.contains(action):
                raise ValueError("Supply atom_id, offset_A [dx, dy] and dwell_s within the action space")
            atom = int(action["atom_id"])
            if self.mode in RATE_MODES:
                si = np.flatnonzero(self.species == 14)
                if len(si) == 1 and self.structure.intact and not self.structure.graph[si[0], atom]:
                    raise ValueError("Choose a carbon bonded to the isolated silicon as relative anchor")
            offset = np.asarray(action["offset_A"], dtype=float)
            dwell = float(action["dwell_s"])
            dose = dwell / c.probe.dwell_s_per_unit
            available = c.exposure_budget - self.exposure
            if dose > available and not np.isclose(dose, available, rtol=1e-13, atol=0):
                raise ValueError("Dwell exceeds the remaining exposure budget")
            focus = self.md["positions"][atom] + np.r_[offset, 0.]
            if np.any(self.locked):
                def nearest(x):
                    xy = self.lattice.delta(x - focus)[:, :2]
                    return np.argmin(np.sum(xy * xy, axis=1))
                if (self.locked[atom] or self.locked[nearest(self.md["positions"])] or
                        nearest(self.lattice.positions) in self.initial_sites[self.locked]):
                    raise ValueError("Protected atom or beam focus")
            return dict(atom=atom, offset_A=offset.tolist(), focus=focus.tolist(), dwell_s=dwell,
                        dose=min(dose, available), direction=0, beam_axis=[0., 0., 1.])
        if self.mode == "direct_force":
            a, f, n = decode_force(action, self.lattice.ids, c.max_force, c.pulse_steps)
            if self.locked[a]:
                raise ValueError("Actuator selected a protected atom")
            return dict(atom=a, vector=f.tolist(), steps=n, dose=0)
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError("Action outside the Gymnasium space")
        if self.mode == "unbiased_md":
            return dict(steps=c.md_steps, dose=0)
        arr = np.asarray(action)
        if arr.dtype.kind not in "iu" or not self._mask()[tuple(arr)]:
            raise ValueError("Unavailable aim, pair, direction or dose")
        a, s, e, d = map(int, arr)
        return dict(atom=a, aim=s, focus=self.aims[s].tolist(), level=e, dose=c.dose_levels[e], direction=d,
                    beam_axis=unit_axis(c.motion.directions[d]).tolist())

    def _advance(
        self,
        count,
        phase,
        *,
        hold=False,
        external=None,
        pair=(0, 1),
        centers=None,
        springs=None,
        bath=False,
    ):
        if not count:
            return
        cfg = self.config.motion
        ext = self.zero if external is None else external
        for start in range(0, count, 32):
            length = min(32, count - start)
            sl = slice(start, start + length + 1)
            try:
                trace = self.engine.advance(
                    length,
                    pair=pair,
                    centers=None if centers is None else centers[sl],
                    springs=None if springs is None else springs[sl],
                    temperature=cfg.temperature_K,
                    damping_fs=cfg.damping_fs if bath else None,
                    external_force=external,
                    phase=phase,
                )
            except (FloatingPointError, OverflowError):
                self._consume(self.engine.last_trace, phase, ext, hold, True)
                raise
            self._consume(trace, phase, ext, hold, start + length == count)
            if self.unsafe:
                raise FloatingPointError(self.unsafe)

    def _consume(self, trace, phase, ext, hold, segment_end):
        for i, f in enumerate(trace):
            self.steps_md += 1
            dx = f["unwrapped"] - self.md["unwrapped"]
            direct_work = float(np.sum(ext * dx))
            transfer = f["transfers_eV"]
            self.work += direct_work + transfer["guide_force_work"]
            if self.energy_transfers is not None:
                self.energy_transfers["direct_work_eV"] += direct_work
                self.energy_transfers["bath_heat_eV"] += transfer["bath_heat"]
                self.energy_transfers["guide_protocol_eV"] += transfer["guide_protocol"]
            self.effort += (
                float(np.sum((ext + f["guiding_forces"]) ** 2))
                * self.config.motion.dt_fs
                / (16.0**2 * 12.0)
            )
            self.md = f
            np.maximum(self.peak_displacement, np.linalg.norm(f["unwrapped"] - self.action_origin, axis=1),
                       out=self.peak_displacement)
            s = self._structure_at(f["unwrapped"])
            self.action_integrity.observe(self.lattice, s, self.initial_sites, self.last_intact_graph, f, hold=hold)
            if s.collision:
                self.unsafe = "collision"
            elif np.any(s.site[self.locked] != self.initial_sites[self.locked]):
                self.unsafe = "protected site changed during MD"
            if self.unsafe:
                # The compiled block may already have advanced farther. Retain the
                # first offending finite geometry and end the episode at that tick.
                self._append(f, phase, self.command, ext, s)
                self.engine.restore_frame(f, external_force=ext)
                return
            if (
                hold
                and self.prehold_site is not None
                and (not s.intact or not np.array_equal(s.site, self.prehold_site))
            ):
                self.prehold_site = None
            for j, g in enumerate(self.goals):
                if hold or g.maintain:
                    ok = self._geometry_ok(g, s, f)
                    if hold:
                        self.hold_ok[j] &= ok
                    if g.maintain:
                        self.maintained[j] &= ok
            if (
                self.steps_md % self.config.motion.stride == 0
                or (segment_end and i == len(trace) - 1)
                or s.collision
            ):
                self._append(f, phase, self.command, ext, s)

    def _perform(self, cmd):
        c = self.config
        cfg = c.motion
        if self.mode == "unbiased_md":
            self._advance(
                c.md_steps,
                "Unbiased NVE" if c.ensemble == "nve" else "Thermal Langevin MD",
                bath=c.ensemble == "langevin",
                hold=True,
            )
            return "passive MD"
        if self.mode in RATE_MODES:
            from atomfab_gym.simulation.literature_backend import perform
            return perform(self, cmd)
        if self.mode == "putting_dune":
            from atomfab_gym.simulation.putting_dune_backend import perform
            return perform(self, cmd)
        if self.mode == "experimental_stem":
            from atomfab_gym.simulation.experimental_stem_backend import perform
            return perform(self, cmd)
        if self.mode == "beam_surrogate":
            from atomfab_gym.simulation.beam_surrogate import perform
            return perform(self, cmd)
        a = cmd["atom"]
        if self.mode == "direct_force":
            f = self.zero.copy()
            f[a] = cmd["vector"]
            self._advance(cmd["steps"], "External-force MD", external=f, bath=True)
        elif self.mode == "impact_motion":
            # Controlled recoil selects the nucleus. The sampled spatial probe instead
            # applies rates at all nuclei around the specified focus.
            events, label = recoil_schedule(
                self.engine,
                a,
                cmd["dose"],
                cfg.directions[cmd["direction"]],
                self.np_random,
                probe=c.probe,
                focus=np.asarray(cmd["focus"]),
            )
            tick = 0
            cmd["impulses"] = []
            for next_tick, atom, dv in events:
                self._advance(next_tick - tick, "Unbiased impact MD")
                hit = apply_recorded_impulse(self.engine, atom, dv, cfg.directions[cmd["direction"]], label)
                energy = hit["energy_eV"]
                self.impulse_work += energy
                self.effort += abs(energy)
                self.md = self.engine.snapshot()
                cmd["impulses"].append(hit)
                self._append(self.md, label, cmd, self.zero)
                tick = next_tick
            self._advance(cfg.impact_steps - tick, "Unbiased impact MD")
        else:
            occupants = np.argsort(self.structure.site)
            carbon = int(occupants[cmd["aim"]])
            if self.mode == "fast":
                rates = c.sensitive_rates if cmd["aim"] in c.sensitive_sites else c.rates
                outcome = rates.draw(self.np_random, cmd["level"])
                cmd["sampled_category"] = outcome
                if outcome == "unintended":
                    alternatives = np.flatnonzero(self._mask()[a, :, cmd["level"], 0])
                    alternatives = alternatives[alternatives != cmd["aim"]]
                    if not len(alternatives):
                        outcome = "miss"
                    else:
                        carbon = int(occupants[self.np_random.choice(alternatives)])
                if outcome in ("exchange", "unintended"):
                    pair = [a, carbon]
                    x = self.md["unwrapped"].copy()
                    x[pair] += self.lattice.delta(x[pair[::-1]] - x[pair])
                    self.engine = AtomicMotion(
                        x, self.species, self.lattice.box, self.engine.config, velocities=self.zero
                    )
                    self.md = self.engine.snapshot()
                self._append(self.md, "Synthetic site transition", cmd, self.zero)
                return "synthetic " + outcome
            path, k = tilted_path(self.engine, self.lattice, self.structure.site, a, carbon)
            self._advance(
                cfg.guide_steps,
                "Guided tilted MD",
                pair=(a, carbon),
                centers=path,
                springs=k * (1 + 0.1 * cmd["level"]),
                bath=True,
            )
            self._advance(cfg.relax_steps, "Guide-off thermal relaxation", bath=True)
        # No fabricated product: test the pre-hold state and every unbiased sample.
        s = self._structure_at(self.md["unwrapped"])
        self.hold_ok = np.array([self._geometry_ok(g, s, self.md) for g in self.goals])
        self.prehold_site = s.site.copy() if s.intact and not s.collision else None
        self._advance(cfg.hold_steps, "Force-off NVE hold", hold=True)
        return "integrated MD"

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Reset before stepping")
        original, old = self.structure, self.md
        previous_metrics, past_effort = self.metrics, self.effort
        start_frames, past_damage = len(self.frames), self.damage_used

        backend_event, failure = self._apply_action(action)
        unsupported = backend_event in _UNSUPPORTED_EVENTS
        dose = self._charge_exposure(backend_event)
        report = self._update_structure(original, old, backend_event)
        damage_increment = self.damage_used - past_damage
        success, components = self._reward(
            previous_metrics, original, report, dose, self.effort - past_effort, damage_increment, unsupported
        )
        reward = sum(components.values())
        self.total_reward += reward
        terminated, truncated, reason = self._episode_end(success, backend_event)
        self._done = terminated or truncated

        outcome = self._endpoint(original, old, report, success, backend_event)
        from atomfab_gym.evaluation.receipts import action_receipt
        integrity = self.action_integrity.result(self.damaged, complete=not self.unsafe, final_graph=self.structure.graph)
        receipt = action_receipt(
            self, self.command, original, old, backend_event, outcome, dose, reason, terminated, truncated,
            self._requested_exposure(action), integrity, damage_increment,
        )
        entry = dict(action_receipt=receipt, event=self.last_event, failure=failure, reward=reward,
                     terminated=terminated, truncated=truncated, structural_event=outcome)
        if self.record:
            if len(self.frames) == start_frames:
                phase = "No actuation" if self.command is None else "Last finite state"
                self._append(self.md, phase, self.command, self.zero)
            self.frames[-1].update(entry, success=success, changes=report)
        self.commands.append(dict(command=self.command, **entry, components=components, termination_reason=reason))
        self.last_observation = self.obs_model.observe(self)
        info = self._step_info(success, report, unsupported)
        return self.last_observation, reward, terminated, truncated, info

    def _apply_action(self, action):
        """Start the verification window and retain the backend event before structural classification."""
        self.action_integrity = ActionIntegrity(self.structure.graph)
        self.action_origin = self.md["unwrapped"]
        self.peak_displacement = np.zeros(len(self.species))
        self.zero = np.zeros_like(self.md["unwrapped"])
        self.hold_ok = np.ones(len(self.goals), bool)
        self.prehold_site = None
        self.unsafe = None
        failure = None
        try:
            cmd = self._decode(action)
        except (ValueError, TypeError, IndexError, OverflowError) as err:
            cmd = None
            failure = str(err)
        self.command = cmd
        self.steps += 1
        if cmd is None:
            return "invalid", failure
        self.selected = cmd.get("atom", self.selected)
        try:
            return self._perform(cmd), None
        except (FloatingPointError, OverflowError, ValueError) as err:
            self.unsafe = str(err)
            return "unstable", self.unsafe

    def _charge_exposure(self, event):
        """Charge delivered exposure, which can differ from the requested dwell."""
        cmd = self.command
        if cmd is None:
            return 0
        dose = cmd["dose"]
        if self.mode in RATE_MODES:
            dose = cmd.get("literature", {}).get("delivered_s", 0.) / self.config.probe.dwell_s_per_unit
        elif event in ("unsupported experimental action", "unsupported Putting Dune action"):
            if not cmd.get(LEDGER_KEYS[self.mode], {}).get("delivered_s"):
                dose = 0
        self.exposure += dose
        self.history[:-1] = self.history[1:]
        vector = (*cmd["offset_A"], 0) if "offset_A" in cmd else cmd.get("vector", (0, 0, 0))
        self.history[-1] = [
            1, cmd.get("atom", -1), cmd.get("aim", -1), dose, cmd.get("direction", -1), *vector, cmd.get("steps", 0),
        ]
        return dose

    def _requested_exposure(self, action):
        """Retain the requested dose for receipts even if the command was rejected."""
        if self.command is not None:
            return self.command["dose"]
        c = self.config
        try:
            if c.relative_beam is not None and isinstance(action, dict):
                value = np.asarray(action.get("dwell_s"))
                if value.shape == () and value.dtype.kind in "fiu" and np.isfinite(value) and value >= 0:
                    requested = float(value) / c.probe.dwell_s_per_unit
                    return requested if np.isfinite(requested) else None
            else:
                arr = np.asarray(action)
                if arr.shape == (4,) and arr.dtype.kind in "iu" and 0 <= arr[2] < len(c.dose_levels):
                    return c.dose_levels[int(arr[2])]
        except (TypeError, ValueError):
            return None
        return None

    def _update_structure(self, original, old, event):
        """Separate sampled events from verified exchanges and persistent damage."""
        self.structure = self._structure_at(self.md["unwrapped"], self.reference_graph)
        report = changes(
            original, self.structure, self.species, old["unwrapped"], self.md["unwrapped"], self.lattice
        )
        if self.mode == "fast":
            report["synthetic_swaps"] = report["exchanges"]
            report["exchanges"] = []
        elif self.mode != "unbiased_md" and (
            self.prehold_site is None or not np.array_equal(self.prehold_site, self.structure.site)
        ):
            report["exchanges"] = []
        damaged = self._damaged_atoms()
        if self.structure.intact and not self.structure.collision:
            self.last_intact_graph = self.structure.graph
        new_damage = bool(damaged - self.damaged or self.unsafe == "collision")
        self.damaged = damaged
        self.damage += int(new_damage)
        self.synthetic_damage += int(event == "synthetic damage")
        self.modeled_knock_on += int(event == "modeled knock-on")
        self.metrics = self._metrics(self.structure, self.md)
        if self.unsafe:
            event = "unstable"
            report["exchanges"] = []
        elif not self.metrics[0]["protected_ok"]:
            event = "protected site changed"
        elif report["exchanges"]:
            event = _EXCHANGE_LABELS.get(self.mode, "verified reciprocal exchange")
        elif new_damage:
            event = "atomistic damage"
        self.last_event = event
        for j, g in enumerate(self.goals):
            if g.maintain:
                self.maintained[j] &= self._geometry_ok(g, self.structure, self.md)
        return report

    def _reward(self, previous_metrics, original, report, dose, effort, damage_increment, unsupported):
        c = self.config
        picked = next((
            m for j, m in enumerate(self.metrics)
            if m["satisfied"] and self.hold_ok[j] and (not self.goals[j].maintain or self.maintained[j])
        ), None)
        invalid = self.command is None
        unstable = bool(self.unsafe or not self.metrics[0]["protected_ok"])
        damage = int(bool(damage_increment))
        success = picked is not None and not (invalid or unsupported or unstable or damage)
        if c.reward_profile == "progress_v1":
            trustworthy = bool(
                self.structure.intact and not (invalid or unsupported or unstable or self.damaged
                                               or damage or self.structure.collision)
            )
            if self.mode == "guided_motion":
                trustworthy &= self.prehold_site is not None
            success &= trustworthy
            distance = min(m["hops"] for m in self.metrics)
            components = c.rewards.progress_components(
                self.progress_anchor, distance, accepted=trustworthy, complete=success, exposure=dose,
                damage=damage, invalid=invalid or unsupported or bool(self.unsafe),
            )
            if trustworthy:
                self.progress_anchor = distance
        else:
            if picked is None:
                picked = min(self.metrics, key=c.rewards.loss)
            components = c.rewards.components(
                min(previous_metrics, key=c.rewards.loss), picked, valid=self.structure.intact, complete=success,
                restored=not original.intact and self.structure.intact, exchanges=len(report["exchanges"]),
                unstable=unstable, dose=dose, damage=damage, invalid=invalid, effort=effort,
            )
        return success, components

    def _episode_end(self, success, backend_event):
        """Terminal outcomes take precedence over abstentions and budget limits."""
        c = self.config
        if self.unsafe:
            return True, False, self.unsafe
        if backend_event == "modeled knock-on":
            return True, False, "modeled knock-on"
        if not self.metrics[0]["protected_ok"]:
            return True, False, "protected site changed"
        if success:
            return True, False, "goal complete"
        if self.damage_used >= c.damage_limit:
            return True, False, "damage limit"
        if backend_event in _UNSUPPORTED_EVENTS:
            return False, True, backend_event
        if self.mode in BEAM_MODES and c.exposure_budget - self.exposure < c.minimum_exposure * (1 - 1e-13):
            return False, True, "exposure budget"
        if (c.reward_profile == "progress_v1" and self.mode in ("fast", "guided_motion", "putting_dune")
                and not self._mask().any()):
            return False, True, "no legal actions at verified geometry" if self.structure.intact else "unverified geometry"
        if self.steps >= c.episode_steps:
            return False, True, "action limit"
        return False, False, None

    def _endpoint(self, original, old, report, success, backend_event):
        c = self.config
        modeled = backend_event == "modeled knock-on"
        outcome = classify_endpoint(self.lattice, self.species, self.initial_sites, original, self.structure,
                                    old, self.md, report, self.damaged, peak_displacement=self.peak_displacement,
                                    unsafe=self.unsafe, success=success, synthetic=self.mode == "fast",
                                    synthetic_damage=backend_event == "synthetic damage")
        if self.mode == "putting_dune":
            outcome["source"] = "Putting Dune " + c.dune_release + " rate model; simulated realization"
        if self.mode == "experimental_stem":
            outcome["source"] = "experimental conditional endpoint; simulated product"
        if self.mode in RATE_MODES:
            outcome.update(source="literature threshold rates; simulated exchange endpoints",
                           modeled_knock_on=modeled, atomistic_damage_product_known=False if modeled else None)
        if self.mode in HYBRID_MODES and modeled:
            product = self.terminal_damage_product
            outcome.update(source="hybrid terminal product", atomistic_damage_product_known=product["verified"],
                           damage_classification=product["classification"], observation_scope="last intact specimen",
                           terminal_vacant_site_ids=product.get("vacant_sites", []))
        return outcome

    def _step_info(self, success, report, unsupported):
        """Expose observable diagnostics without leaking hidden events to image policies."""
        info = self._info(success)
        entry = self.commands[-1]
        cmd = self.command
        outcome = entry["structural_event"]
        image = self.config.observation == "image"
        key = LEDGER_KEYS.get(self.mode)
        ledger = (cmd or {}).get(key)
        if self.mode in ("putting_dune", "experimental_stem"):
            info["response_supported"] = ledger["supported"] if ledger else None
            info[key + "_outcome"] = UserDict(deepcopy(ledger)) if ledger is not None and not image else None
        elif self.mode == "beam_surrogate":
            info["response_supported"] = None if ledger is None else all(hit["supported"] for hit in ledger["events"])
            info["state_scope"] = "last accepted state before unresolved collision" if unsupported else "surrogate endpoint"
        info["termination_reason"] = entry["termination_reason"]
        if image:
            info["event"] = "invalid" if cmd is None else "observation acquired"
            info["selected_action"] = {k: v for k, v in (cmd or {}).items()
                                       if k != "impulses" and k not in LEDGER_KEYS.values()}
            if entry["terminated"]:
                info["termination_reason"] = "goal complete" if success else "episode terminated"
        else:
            if self.mode in HYBRID_MODES and outcome["modeled_knock_on"]:
                info["terminal_damage_product"] = deepcopy(self.terminal_damage_product)
            info.update(action_receipt=UserDict(deepcopy(entry["action_receipt"])), changes=report,
                        reward_components=entry["components"], failure=entry["failure"],
                        structural_event=deepcopy(outcome), selected_action=deepcopy(cmd) if cmd else {})
            for field in ("exchange_success", "topology_valid", "structural_damage", "goal_complete", "numerically_stable"):
                info[field] = outcome[field]
            # Gymnasium stacks plain dicts recursively, conflating missing ledger entries with zero.
            if key in info["selected_action"]:
                info["selected_action"][key] = UserDict(info["selected_action"][key])
            if info.get("response_supported") is None:
                info.pop("response_supported", None)
        if self._done:
            summary = self._episode_summary(success, unsupported)
            entry["episode_summary"] = summary
            if self.record:
                self.frames[-1]["episode_summary"] = deepcopy(summary)
            if image:
                fields = ("mode", "steps", "exposure", "goal_complete", "damage_used", "termination_reason")
                info["episode_summary"] = {k: info[k] for k in fields}
            else:
                info["episode_summary"] = deepcopy(summary)
        return info

    def _episode_summary(self, success, unsupported):
        last = self.commands[-1]
        outcome = last["structural_event"]
        summary = dict(
            mode=self.mode, steps=self.steps, exposure=self.exposure, termination_reason=last["termination_reason"],
            goal_complete=success, damage_used=self.damage_used, exchange_success=outcome["exchange_success"],
            topology_valid=outcome["topology_valid"], structural_damage=outcome["structural_damage"],
            numerically_stable=outcome["numerically_stable"], final_event_types=outcome["types"],
            unassigned_sites=int(np.sum(self.structure.site < 0)), synthetic_damage_events=self.synthetic_damage,
            atomistic_damage_events=self.damage,
        )
        if self.mode not in RATE_MODES:
            summary["verified_exchanges"] = sum(
                len(entry.get("structural_event", {}).get("atoms_by_type", {}).get("verified_exchange", [])) // 2
                for entry in self.commands
            )
        if self.mode not in LEDGER_KEYS:
            return summary
        key = LEDGER_KEYS[self.mode]
        ledgers = [(entry["command"] or {}).get(key, {}) for entry in self.commands]
        summary["delivered_beam_s"] = sum(x.get("delivered_s", 0.) for x in ledgers)
        if self.mode in RATE_MODES:
            events = [hit for ledger in ledgers for hit in ledger.get("events", ())]
            summary.update(
                modeled_knock_on_events=self.modeled_knock_on,
                verified_exchanges=sum(hit["type"] == "exchange" and hit["realized"] is True for hit in events),
                incident_electrons=sum(x.get("incident_electrons", 0.) for x in ledgers),
                realization_failures=sum(hit["realized"] is False for hit in events),
            )
        elif self.mode == "beam_surrogate":
            summary.update(backend_version=self.beam_model.version,
                           expected_electrons=sum(x.get("expected_electrons", 0) for x in ledgers),
                           collisions=sum(len(x.get("events", ())) for x in ledgers),
                           response_censored=unsupported)
        else:
            summary.update(physical_damage_probability=None,
                           realization_failures=sum(x.get("realization_success") is False for x in ledgers))
            if self.mode == "putting_dune":
                summary.update(sampled_hops=sum(len(x.get("events", ())) for x in ledgers),
                               rate_source=self.config.dune_release)
            else:
                summary.update(expected_electrons=sum(x.get("incident_electrons", 0) for x in ledgers),
                               backend_version=self.stem_model.version)
        return summary

    def render(self):
        try:
            from atomfab_gym.visualization.rendering import fabrication_figure
            return fabrication_figure(self)
        except ModuleNotFoundError as error:
            if error.name in ("plotly","matplotlib"):
                raise ImportError("Trajectory rendering requires atomfab-gym[viewer]") from error
            raise

    def save(self, path):
        from .episode_io import save_episode

        save_episode(self, path)

    @classmethod
    def load(cls, path):
        from .episode_io import resume_episode

        return resume_episode(path)

    def close(self):
        self._done = True
