"""AFM tip kernels and per-line degradation schedules. All lengths are in nm.

A kernel is the structuring element T_y(u, v) <= 0 of D-004,

    I(x, y) = max_{u, v} [S(x - u, y - v) + T_y(u, v)],

sampled as kernel[i, j] = T((j - h) * pitch, (i - h) * pitch) with the apex at
kernel[h, h] = 0. u runs along the fast axis (columns), v along the slow axis
(rows). Under this formula a sharp spike is imaged as the kernel itself, so a
kernel lobe at (+du, +dv) draws a ghost at (+du, +dv) from each feature; the
probe material that causes it sits at (-du, -dv) from the apex.

A kernel covers a finite square. Outside it the tip is taken as absent, which
is exact once the half-width reaches support_radius_nm(state, relief) for the
peak-to-valley relief of the scanned surface.

A schedule is a list with one TipState per scan line. A change takes effect at
the start of a line. z_offset_nm is a baseline shift for the digital twin to
add to that line; kernels never contain it. Shapes and default ranges are
synthetic and are not calibrated to any instrument or probe.
"""

from dataclasses import dataclass, replace
from numbers import Integral, Real
from types import MappingProxyType

import numpy as np


CLASSES = ("clean", "gradual_blunting", "abrupt_fracture", "double_tip",
           "debris_pickup")
PROFILES = ("cone", "paraboloid")


# Stable v1 geometries for manifest replay. Each entry lists contacts in nm
# (du, dv, recess, major curvature radius, minor curvature radius, angle_deg).
# Contact zero is at the origin; offsets follow the D-004 kernel convention.
DEBRIS_CATALOG = MappingProxyType({
    "tapered_cluster": ((0, 0, 0, 13, 8, 0), (26, 2, 1, 48, 20, 6),
                        (52, -2, 2.3, 24, 9, -7), (-3, 16, 0.2, 8, 6, 8),
                        (-5, -15, 0.4, 10, 6, -10)),
    "fork": ((0, 0, 0, 22, 6, 0), (22, 10, 0.5, 35, 4, 30),
             (22, -10, 0.7, 35, 4, -30)),
    "crescent": ((0, 0, 0, 7, 5, 0), (10, 15, 0.4, 22, 5, 38),
                 (29, 20, 0.7, 20, 5, 0), (47, 13, 1.0, 18, 5, -42)),
    "tripod": ((0, 0, 0, 10, 9, 0), (32, 0, 0.4, 10, 8, 18),
               (15, 30, 0.7, 11, 9, -15)),
    "comb": ((0, 0, 0, 35, 5, 90), (14, -22, 1, 29, 4, 0),
             (16, 0, 0.3, 31, 4, 0), (13, 22, 0.7, 27, 4, 0)),
    "bent_needle": ((0, 0, 0, 48, 3, 0), (28, 2, 0.5, 24, 3, 8),
                    (45, 14, 1.2, 26, 3, 53)),
    "cross_flake": ((0, 0, 0, 52, 4, 0), (0, 5, 0.4, 46, 4, 90),
                    (0, -17, 1.5, 16, 4, 90)),
    "knotted_chain": ((0, 0, 0, 10, 9, 10), (21, 5, 0.4, 12, 10, -10),
                      (42, -2, 0.8, 10, 9, 15), (63, 4, 1.2, 8, 7, 0)),
    "faceted_plate": ((0, 0, 0, 31, 21, 20), (16, 5, 0.4, 24, 18, -10),
                      (3, 18, 0.8, 22, 12, 28)),
    "satellite_grain": ((0, 0, 0, 32, 21, -25), (-35, 18, 0.5, 7, 5, 12),
                        (30, -25, 1.3, 5, 4, -18)),
})


def _positive(value):
    return isinstance(value, Real) and not isinstance(value, bool) and 0 < value < np.inf


def _floats(values, count, name):
    try:
        values = tuple(float(x) for x in values)
    except TypeError:
        values = ()
    if len(values) != count or not np.isfinite(values).all():
        raise ValueError(f"{name} must hold {count} finite numbers")
    return values


@dataclass(frozen=True)
class TipState:
    """Tip geometry during one scan line. The default is the nominal probe.

    profile "cone" is a cone of half-angle half_angle_deg (from the tip axis)
    with a tangent spherical cap of radius radius_nm. "paraboloid" is
    r^2 / (2 radius_nm) and ignores the half-angle. plateau_radius_nm > 0 cuts
    the apex off flat at that radius.

    second_apex = (du, dv, dz, radius): a second tip of the same profile, apex
    at kernel offset (du, dv) and dz >= 0 below the main apex.
    debris = (du, dv, dz, radius_a, radius_b, angle_deg): an elliptic
    paraboloid lobe, top at kernel offset (du, dv) and dz >= 0 below the main
    apex, with curvature radius radius_a along the axis rotated angle_deg from
    +u toward +v and radius_b across it. debris_cluster holds additional lobes
    in the same format. All lobes share the kernel reference frame.
    """

    radius_nm: float = 2.0
    half_angle_deg: float = 15.0
    profile: str = "cone"
    plateau_radius_nm: float = 0.0
    second_apex: tuple = None
    debris: tuple = None
    z_offset_nm: float = 0.0
    debris_cluster: tuple = ()

    def __post_init__(self):
        if not _positive(self.radius_nm):
            raise ValueError("radius_nm must be positive and finite")
        if not _positive(self.half_angle_deg) or self.half_angle_deg >= 90:
            raise ValueError("half_angle_deg must lie strictly between 0 and 90")
        if self.profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}")
        _floats((self.z_offset_nm,), 1, "z_offset_nm")
        if _floats((self.plateau_radius_nm,), 1, "plateau_radius_nm")[0] < 0:
            raise ValueError("plateau_radius_nm must not be negative")
        if self.second_apex is not None:
            apex = _floats(self.second_apex, 4, "second_apex")
            if apex[2] < 0 or apex[3] <= 0:
                raise ValueError("second_apex needs dz >= 0 and a positive radius")
            object.__setattr__(self, "second_apex", apex)
        if self.debris is not None:
            object.__setattr__(self, "debris", _debris_lobe(self.debris))
        object.__setattr__(self, "debris_cluster",
                           tuple(_debris_lobe(lobe) for lobe in self.debris_cluster))

    @property
    def debris_lobes(self):
        return ((self.debris,) if self.debris is not None else ()) + self.debris_cluster


def _debris_lobe(values):
    lobe = _floats(values, 6, "debris lobe")
    if lobe[2] < 0 or min(lobe[3:5]) <= 0:
        raise ValueError("debris lobe needs dz >= 0 and positive radii")
    return lobe


def _depth(r, radius, half_angle_deg, profile):
    """Height of the tip surface above its apex at lateral distance r."""
    if profile == "paraboloid":
        return r * r / (2 * radius)
    angle = np.radians(half_angle_deg)
    tangent = radius * np.cos(angle)  # cap and cone meet here with equal slope
    cap = radius - np.sqrt(radius ** 2 - np.minimum(r, tangent) ** 2)
    return cap + np.maximum(r - tangent, 0) / np.tan(angle)


def _reach(depth, radius, half_angle_deg, profile):
    """Lateral distance at which the tip surface is `depth` above its apex."""
    if profile == "paraboloid":
        return np.sqrt(2 * radius * depth)
    angle = np.radians(half_angle_deg)
    cap = radius * (1 - np.sin(angle))
    if depth <= cap:
        return np.sqrt(depth * (2 * radius - depth))
    return radius * np.cos(angle) + (depth - cap) * np.tan(angle)


def _plateau_depth(state):
    return _depth(state.plateau_radius_nm, state.radius_nm, state.half_angle_deg,
                  state.profile)


def tip_kernel(state, pixel_size_nm, half_width_px):
    """Return the float32 kernel T[K, K] <= 0 in nm, K = 2 * half_width_px + 1.

    The analytic tip is point-sampled at the pixel pitch, so an off-grid
    second apex is sampled slightly below its true top.
    """
    if not _positive(pixel_size_nm):
        raise ValueError("pixel_size_nm must be a positive finite scalar")
    if (not isinstance(half_width_px, Integral) or isinstance(half_width_px, bool)
            or half_width_px < 0):
        raise ValueError("half_width_px must be a nonnegative integer")
    s = state
    u = np.arange(-half_width_px, half_width_px + 1) * float(pixel_size_nm)
    v = u[:, None]
    depth = _depth(np.hypot(u, v), s.radius_nm, s.half_angle_deg, s.profile)
    kernel = 0.0 - np.maximum(depth - _plateau_depth(s), 0)
    if s.second_apex:
        du, dv, dz, radius = s.second_apex
        second = _depth(np.hypot(u - du, v - dv), radius, s.half_angle_deg, s.profile)
        kernel = np.maximum(kernel, -dz - second)
    for du, dv, dz, radius_a, radius_b, angle in s.debris_lobes:
        cos, sin = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        along = (u - du) * cos + (v - dv) * sin
        across = (v - dv) * cos - (u - du) * sin
        lobe = along ** 2 / (2 * radius_a) + across ** 2 / (2 * radius_b)
        kernel = np.maximum(kernel, -dz - lobe)
    return kernel.astype(np.float32)


def support_radius_nm(state, relief_nm):
    """Return a distance beyond which T <= -relief_nm everywhere.

    Tip points that low cannot touch a surface whose peak-to-valley height is
    relief_nm, so a kernel reaching this far gives the same image as the full
    tip. The bound is tight for a single apex and conservative otherwise.
    """
    if not _positive(relief_nm):
        raise ValueError("relief_nm must be positive and finite")
    s = state
    reach = _reach(relief_nm + _plateau_depth(s), s.radius_nm, s.half_angle_deg,
                   s.profile)
    if s.second_apex and relief_nm > s.second_apex[2]:
        du, dv, dz, radius = s.second_apex
        reach = max(reach, np.hypot(du, dv)
                    + _reach(relief_nm - dz, radius, s.half_angle_deg, s.profile))
    for du, dv, dz, radius_a, radius_b, _ in s.debris_lobes:
        if relief_nm <= dz:
            continue
        reach = max(reach, np.hypot(du, dv)
                    + np.sqrt(2 * max(radius_a, radius_b) * (relief_nm - dz)))
    return float(reach)


def half_width_px(states, pixel_size_nm, relief_nm):
    """Return one half-width in pixels that is sufficient for every state."""
    reach = max(support_radius_nm(s, relief_nm) for s in set(states))
    return int(np.ceil(reach / pixel_size_nm))


def radius_per_line(schedule):
    """Return the float32 cap radius R(y) of the main apex for every line.

    Plateaus, second apexes and debris do not enter this number.
    """
    return np.array([s.radius_nm for s in schedule], dtype=np.float32)


def hold_tip_state(state, n_lines):
    """Hold the current lab-frame tip for another scan in the same session."""
    if not isinstance(n_lines, Integral) or isinstance(n_lines, bool) or n_lines < 1:
        raise ValueError("n_lines must be a positive integer")
    if not isinstance(state, TipState):
        raise TypeError("state must be a TipState")
    return [state] * n_lines


# Keyword parameters of each class. None marks a required parameter, except
# for radius_nm (defaults to the base radius) and detach_line (no detachment).
_PARAMS = {
    "clean": {},
    "gradual_blunting": {"max_radius_nm": None, "rate_nm_per_line": None},
    "abrupt_fracture": {"radius_nm": None, "plateau_radius_nm": 0.0,
                        "z_transient_nm": 0.0},
    "double_tip": {"offset_nm": None, "radius_nm": None},
    "debris_pickup": {"offset_nm": None, "lobe_radii_nm": None, "angle_deg": 0.0,
                      "debris_cluster": (), "z_jump_nm": 0.0, "detach_line": None, "detach_fraction": 1.0},
}
_OPTIONAL = ("radius_nm", "detach_line")


def tip_schedule(kind, onset_line=-1, *, n_lines=1024, base=TipState(), **params):
    """Return a list of n_lines TipState for one member of CLASSES.

    Lines before onset_line hold `base` itself. "clean" takes onset_line -1.

    gradual_blunting: max_radius_nm, rate_nm_per_line. R(y) = R0 +
        rate * (y - onset_line), capped at max_radius_nm; line onset_line
        itself still has R0, as in the frozen specification.
    abrupt_fracture: radius_nm (new cap radius) and/or plateau_radius_nm from
        onset_line on; z_transient_nm shifts line onset_line only.
    double_tip: offset_nm = (du, dv, dz), radius_nm of the second apex.
    debris_pickup: debris_shape_id selects a persistent catalog entry.
        Explicit geometry for earlier manifests accepts offset_nm = (du, dv, dz), lobe_radii_nm = (a, b),
        angle_deg, optional extra debris_cluster lobes and signed z_jump_nm. From detach_line on, a detach_fraction of 1
        restores `base`; a smaller fraction f scales the lobe radii and the
        baseline jump by 1 - f.
    """
    if kind not in CLASSES:
        raise ValueError(f"kind must be one of {CLASSES}")
    if not isinstance(n_lines, Integral) or isinstance(n_lines, bool) or n_lines < 1:
        raise ValueError("n_lines must be a positive integer")
    if not isinstance(onset_line, Integral) or isinstance(onset_line, bool):
        raise ValueError("onset_line must be an integer")
    if kind == "debris_pickup" and "debris_shape_id" in params:
        if len(params) != 1:
            raise ValueError("a fixed catalog shape takes only debris_shape_id")
        shape_id = params["debris_shape_id"]
        if shape_id not in DEBRIS_CATALOG:
            raise ValueError(f"unknown debris_shape_id: {shape_id!r}")
        first, *others = DEBRIS_CATALOG[shape_id]
        params = dict(offset_nm=first[:3], lobe_radii_nm=first[3:5],
                      angle_deg=first[5], debris_cluster=others)
    unknown = set(params) - set(_PARAMS[kind])
    if unknown:
        raise TypeError(f"{kind} does not take {sorted(unknown)}")
    p = {**_PARAMS[kind], **params}
    missing = [k for k, v in p.items() if v is None and k not in _OPTIONAL]
    if missing:
        raise TypeError(f"{kind} requires {missing}")
    if kind == "clean":
        if onset_line != -1:
            raise ValueError("a clean schedule has onset_line -1")
        return hold_tip_state(base, n_lines)
    if not 0 <= onset_line < n_lines:
        raise ValueError("onset_line must index a scan line")

    rows = hold_tip_state(base, n_lines)
    tail = n_lines - onset_line
    if kind == "gradual_blunting":
        if p["rate_nm_per_line"] <= 0 or p["max_radius_nm"] < base.radius_nm:
            raise ValueError("blunting needs a positive rate and max_radius_nm >= R0")
        state = base
        for y in range(onset_line, n_lines):
            radius = min(base.radius_nm + p["rate_nm_per_line"] * (y - onset_line),
                         float(p["max_radius_nm"]))
            if radius != state.radius_nm:
                state = replace(base, radius_nm=radius)
            rows[y] = state
    elif kind == "abrupt_fracture":
        post = replace(base, plateau_radius_nm=float(p["plateau_radius_nm"]),
                       radius_nm=float(p["radius_nm"] or base.radius_nm))
        if post == base:
            raise ValueError("a fracture must change the radius or add a plateau")
        rows[onset_line:] = [post] * tail
        if p["z_transient_nm"]:
            rows[onset_line] = replace(
                post, z_offset_nm=base.z_offset_nm + float(p["z_transient_nm"]))
    elif kind == "double_tip":
        second = (*_floats(p["offset_nm"], 3, "offset_nm"),
                  p["radius_nm"] or base.radius_nm)
        rows[onset_line:] = [replace(base, second_apex=second)] * tail
    else:
        offset = _floats(p["offset_nm"], 3, "offset_nm")
        radius_a, radius_b = _floats(p["lobe_radii_nm"], 2, "lobe_radii_nm")
        jump = float(p["z_jump_nm"])

        cluster = tuple(_debris_lobe(lobe) for lobe in p["debris_cluster"])

        def loaded(keep):
            lobe = (*offset, radius_a * keep, radius_b * keep, p["angle_deg"])
            extra = tuple((u, v, z, a * keep, b * keep, angle)
                          for u, v, z, a, b, angle in cluster)
            return replace(base, debris=lobe, debris_cluster=base.debris_cluster + extra,
                           z_offset_nm=base.z_offset_nm + jump * keep)

        rows[onset_line:] = [loaded(1.0)] * tail
        detach = p["detach_line"]
        if detach is not None:
            lost = p["detach_fraction"]
            if (not isinstance(detach, Integral) or isinstance(detach, bool)
                    or not onset_line < detach < n_lines or not 0 < lost <= 1):
                raise ValueError("detach_line must follow onset_line inside the "
                                 "scan, with detach_fraction in (0, 1]")
            after = base if lost == 1 else loaded(1.0 - lost)
            rows[detach:] = [after] * (n_lines - detach)
    return rows


def sample_tip_schedule(kind, *, seed, pixel_size_nm=1.0, n_lines=1024,
                        base=TipState()):
    """Draw a seeded schedule; return (schedule, metadata).

    metadata holds degradation_class, onset_line, detach_line (-1 if none),
    tip_params and seed, all JSON-serializable. tip_schedule(kind, onset_line,
    n_lines=n_lines, base=base, **tip_params) rebuilds the schedule exactly.

    Ranges set by the frozen specification, for n_lines = 1024: onset in
    [103, 921], blunting max radius in [10, 35] nm, fracture radius in
    [10, 40] nm. The sampled damage persists; class 4 records debris_shape_id
    in tip_params. Every other range is a
    synthetic default. Second-apex offsets are snapped to the pixel grid so
    the apex top is sampled. Rerun with identical arguments and NumPy version
    to replay a draw.
    """
    if kind not in CLASSES:
        raise ValueError(f"kind must be one of {CLASSES}")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not _positive(pixel_size_nm):
        raise ValueError("pixel_size_nm must be a positive finite scalar")
    if not isinstance(n_lines, Integral) or isinstance(n_lines, bool) or n_lines < 32:
        raise ValueError("n_lines must be an integer of at least 32")
    class_id = CLASSES.index(kind)
    rng = np.random.Generator(np.random.PCG64([int(seed), class_id]))
    pitch = float(pixel_size_nm)

    def uniform(low, high):
        return float(rng.uniform(low, high))

    onset, p = -1, {}
    if kind != "clean":
        # randint upper bound is exclusive. Integer arithmetic keeps both
        # endpoints open even when the number of lines is divisible by ten.
        n = int(n_lines)
        onset = int(rng.integers(n // 10 + 1, (9 * n + 9) // 10))
    if kind == "gradual_blunting":
        peak = uniform(10, 35)
        ramp = int(rng.integers(n_lines // 32, 7 * n_lines // 32 + 1))
        p = {"max_radius_nm": peak, "rate_nm_per_line": (peak - base.radius_nm) / ramp}
    elif kind == "abrupt_fracture":
        mode = int(rng.integers(3))  # radius step, plateau, or both
        radius = base.radius_nm if mode == 1 else uniform(10, 40)
        plateau = (0.0, uniform(5, 20), uniform(0.3, 0.8) * radius)[mode]
        p = {"radius_nm": radius, "plateau_radius_nm": plateau}
    elif kind == "double_tip":
        distance, bearing = uniform(5, 40), uniform(0, 2 * np.pi)
        du = pitch * round(distance * np.cos(bearing) / pitch)
        dv = pitch * round(distance * np.sin(bearing) / pitch)
        if du == dv == 0:
            du = pitch
        p = {"offset_nm": [du, dv, uniform(0, 3)], "radius_nm": uniform(2, 6)}
    elif kind == "debris_pickup":
        ids = tuple(DEBRIS_CATALOG)
        p = {"debris_shape_id": ids[int(rng.integers(len(ids)))]}

    schedule = tip_schedule(kind, onset, n_lines=n_lines, base=base, **p)
    metadata = {"degradation_class": class_id, "onset_line": onset,
                "detach_line": -1,
                "tip_params": p, "seed": int(seed)}
    return schedule, metadata
