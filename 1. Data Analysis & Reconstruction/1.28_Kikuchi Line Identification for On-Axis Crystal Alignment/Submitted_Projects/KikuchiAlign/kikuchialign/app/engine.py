"""Everything behind the window: reading the parameters, measuring the pole, tilt answers, other zones, calibration.
Angles are degrees at this level and radians inside the modules. Nothing here can move a microscope."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kikuchialign.diffraction.band_detection import detect_bands
from kikuchialign.diffraction.crystal_indexing import INV_D_MAX, MIN_F, index_bands, zone_at
from kikuchialign.diffraction.orientation_matrix import holder_orientation, navigate
from kikuchialign.diffraction import edge_pairs
from kikuchialign.diffraction.pole_detection import Pole, _fit, find_poles
from kikuchialign.digital_twin.crystal_model import Crystal
from kikuchialign.files.image_loader import Pattern, load_pattern
from kikuchialign.files.scale import get_scale
from kikuchialign.mechanics.inverse_kinematics import TiltLimits, solve
from kikuchialign.mechanics.rotation_model import StageRotation
from kikuchialign.optics.beam_center import find_beam_center
from kikuchialign.optics.camera_calibration import design_report, fit
from kikuchialign.optics.detector_projection import Camera, wavelength_nm

ROOT = Path(__file__).resolve().parents[2]
STAGE = StageRotation()                     # alpha outer along x, beta inner along y; signs are absorbed by the camera calibration
rad, deg = np.radians, np.degrees
NAMES = ("alpha", "beta")
N_POLES, NEAR, NEAR_WIDTH = 4, 8.0, 6.0     # candidates tried; deg
HOLDER = 30.0                               # deg, reach of both tilts until the user sets the limits; not measured on the real holder
CRYSTALS, MAX_CELL = ROOT / "crystals", 8000.0     # MAX_CELL: Å³, 20 Å x 20 Å x 20 Å
NO_AXIS = "No zone axis found, so no ✕ is drawn. It is probably more than 6° away, or the crystal on the left is not the right one. Choose the crystal, or tilt a few degrees and take a new image."
MIN_QUALITY = 0.25
SCAN = "scanning file"               # source of values that were not measured together with the pattern


# ------------------------------------------------------------------ reading the file
@dataclass
class Value:
    value: float
    source: str


@dataclass
class Loaded:
    path: Path
    pattern: Pattern
    img: np.ndarray                         # footer removed, binned: what the analysis sees
    bin: int
    stage: dict = field(default_factory=dict)        # name -> Value
    kv: Value | None = None
    per_px: Value | None = None             # 1/nm per ORIGINAL pixel
    nearest: dict | None = None             # stage reading of the scanning file saved closest in time
    notes: list = field(default_factory=list)
    info: dict = field(default_factory=dict)         # everything else the file says

    def to_image(self, p):
        """Analysis pixel (column, row) -> original pixel."""
        return np.asarray(p, float) * self.bin + (self.bin - 1) / 2

    def from_image(self, p):
        return (np.asarray(p, float) - (self.bin - 1) / 2) / self.bin


def emi_parameters(path) -> dict:
    """All labelled values of a TIA file: {'Stage A': (-3.08, 'deg'), ...}. Empty when the file holds only the image."""
    with open(path, "rb") as fh:                       # the text stands behind the image: no need to read 33 MB for it
        size = fh.seek(0, 2)
        fh.seek(max(0, size - 400_000))
        t = fh.read().decode("latin1")
        if "<Label>" not in t and size > 400_000:
            fh.seek(0)
            t = fh.read().decode("latin1")
    out = {}
    for label, value, unit in re.findall(r"<Label>([^<]+)</Label>\s*<Value>([^<]*)</Value>\s*<Unit>([^<]*)</Unit>", t):
        out.setdefault(label.strip(), (value.strip(), unit.strip()))
    d = re.search(r"<AcquireDate>([^<]+)", t)
    if d:
        out["Acquired"] = (d[1].strip(), "")
    v = re.search(r"<AcceleratingVoltage>([\d.]+)<", t)
    if v and float(v[1]) > 0:
        out.setdefault("High tension", (str(float(v[1]) / 1e3), "kV"))
    return out


def _stage_from(par: dict, source: str) -> dict:
    out = {}
    for name, label in zip(NAMES, ("Stage A", "Stage B")):
        try:
            v, u = par[label]
            out[name] = Value(float(v) * (180 / np.pi if u == "rad" else 1.0), source)
        except (KeyError, ValueError):
            pass
    return out


def angles_in_name(name: str):
    """alpha, beta from 'alpha_+2.257_beta_+4.538' or from hundredths of a degree as in 'FluCam -526 +288'.
    Other angles such as zoneAlpha or dAlpha are not the tilt of the stage."""
    m = re.search(r"(?<![a-z])alpha[_ =]*([+-]?\d+(?:\.\d+)?).*?(?<![a-z])beta[_ =]*([+-]?\d+(?:\.\d+)?)", name, re.I)
    if m:
        return float(m[1]), float(m[2])
    m = re.search(r"(?<![\d.])([+-]?\d{3})(?:\s+|(?=[+-]))([+-]?\d{3})(?!\d)", name)
    return (int(m[1]) / 100, int(m[2]) / 100) if m else None


def _seconds(text: str):
    m = re.search(r"(?<!\d)(\d{1,2})[.:](\d{2})[.:](\d{2})(?!\d)", text)
    return int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) if m else None


_SEEN: dict = {}


def _stage_files(path: Path):
    """Other .emi files with a tilt reading: same folder, its subfolders and the folder above."""
    for d in dict.fromkeys([path.parent, *(p for p in path.parent.iterdir() if p.is_dir()), path.parent.parent]):
        try:
            files = list(d.glob("*.emi"))
        except OSError:
            continue
        for f in files:
            if f == path or "flucam" in f.name.lower():
                continue
            try:
                key = (str(f), f.stat().st_mtime)
                if key not in _SEEN:
                    par = emi_parameters(f)
                    _SEEN[key] = ({k: v.value for k, v in _stage_from(par, "").items()}, _seconds(par.get("Acquired", ("", ""))[0]))
            except OSError:
                continue
            st, t = _SEEN[key]
            if len(st) == 2 and t is not None:
                yield f, st, t


def nearest_stage(path: Path):
    """Alpha and beta of the file saved closest in time, within 30 minutes."""
    t0, best = _seconds(path.name), None
    if t0 is None:
        return None
    for f, st, t in _stage_files(path):
        gap = (t - t0 + 43200) % 86400 - 43200
        if abs(gap) <= 1800 and (best is None or abs(gap) < abs(best["gap_s"])):
            best = {"file": f.name, "gap_s": int(gap), "stage": st}
    return best


def gap_text(gap_s: int) -> str:
    g = abs(gap_s)
    return (f"{g} s" if g < 120 else f"{round(g / 60)} min") + (" later" if gap_s > 0 else " earlier")


def load(path) -> Loaded:
    path = Path(path)
    pat = load_pattern(path)
    a = np.asarray(pat.data, float)
    if not np.isfinite(a).all():
        a = np.where(np.isfinite(a), a, np.nanmedian(a))
    if pat.annotation_rows:
        a = a[: a.shape[0] - pat.annotation_rows]
    b = max(1, int(np.ceil(max(a.shape) / 900)))
    if b > 1:
        h, w = (a.shape[0] // b) * b, (a.shape[1] // b) * b
        a = a[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3))
    q = Loaded(path, pat, a, b)
    if path.suffix.lower() == ".emi":
        par = emi_parameters(path)
        q.info = par
        q.stage = _stage_from(par, "from the file")
        if "High tension" in par:
            try:
                q.kv = Value(float(par["High tension"][0]), "from the file")
            except ValueError:
                pass
    if "alpha" not in q.stage:
        ab = angles_in_name(path.stem)
        if ab is None and path.suffix.lower() == ".emi":
            q.nearest = nearest_stage(path)
        if ab:
            q.stage.update(alpha=Value(ab[0], "from the file name"), beta=Value(ab[1], "from the file name"))
    if q.kv is None and pat.calibration.voltage_kv:
        q.kv = Value(float(pat.calibration.voltage_kv), "from the file")
    s = get_scale(pat)
    if s is not None:
        src = "from the file" if s.source == "file" else "read from the scale bar, about 1 %"
        if s.unit == "1/nm":
            q.per_px = Value(s.per_px, src)
        elif s.unit == "mrad" and q.kv:
            q.per_px = Value(s.per_px / 1e3 / wavelength_nm(q.kv.value), src)
        elif s.unit == "nm":
            pat.is_diffraction = False
    if path.suffix.lower() in (".jpg", ".jpeg"):
        q.notes.append("JPG compression can move the pole. Use the .emi or .tif of this pattern if you have it.")
    if pat.is_diffraction is False:
        q.notes.insert(0, "This is an image of the specimen, not a diffraction pattern.")
    return q


# ------------------------------------------------------------------ camera profiles
def load_profiles() -> dict:
    """The FluCam first, then the camera of the 200 kV GaAs simulations. Other files in the folder are ignored."""
    out = {}
    for f in (ROOT / "profiles" / n for n in ("flucam_300kV.json", "simulation_200kV.json")):
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
            p["cases"][0]["rotation_deg"], p["kv"], p["per_px"]
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
        p["file"] = f.name
        out[p["name"]] = p
    return out


def may_use(q: Loaded, p: dict) -> bool:
    """The camera of a simulation is only for images whose file says that they are simulated."""
    return not p.get("simulation") or "simulation" in str(q.pattern.metadata.get("kind", ""))


def guess_profile(q: Loaded, profiles: dict):
    """The best calibrated camera whose image size and scale match, or None."""
    fit_ = [p for p in profiles.values() if may_use(q, p) and q.per_px and q.pattern.shape[1] == p["shape"][1] and abs(q.per_px.value / p["per_px"] - 1) < (0.005 if q.per_px.source == "from the file" else 0.03)
            and (abs(q.kv.value - p["kv"]) < 1 if q.kv else not p.get("simulation"))]                      # a real camera never looks like a simulation
    return max(fit_, key=lambda p: (bool(p.get("beta_known")), p.get("n_tilts", 0)), default=None)          # decided mirror first, then the most tilts


def cameras(profile, per_px, kv) -> list[tuple[str, Camera]]:
    """One camera if it is fully calibrated, two if the mirror is open, none if the rotation is unknown."""
    if not profile:
        return []
    one = len(profile["cases"]) == 1
    out = []
    for c in profile["cases"]:
        t = "" if one else ("Camera mirrored" if c["mirrored"] else "Camera not mirrored")
        out.append((t, Camera(per_px, kv, rad(c["rotation_deg"]), c["mirrored"], c["scale"], profile["law"])))
    fav = profile.get("favoured_mirrored")
    return sorted(out, key=lambda o: fav is not None and o[1].mirrored != fav)


# ------------------------------------------------------------------ measuring
@dataclass
class Detection:
    beam: np.ndarray                        # analysis pixels
    beam_sigma: float
    bands: list
    poles: list
    beam_by_hand: bool = False


@dataclass
class Case:
    """One answer."""
    label: str
    camera: Camera
    n: np.ndarray
    total: float
    result: object = None                   # IKResult, rad
    sigma: tuple = (np.nan, np.nan)         # deg
    R: np.ndarray | None = None
    zone: tuple | None = None


@dataclass
class Measurement:
    pole: Pole | None
    hkl: list
    score: float
    quality: float
    total: float | None                     # deg
    total_sigma: float | None
    cases: list
    problem: str = ""
    by_hand: bool = False
    zone: tuple | None = None               # also without a calibrated camera


def is_lacbed(q: Loaded) -> bool:
    return q.pattern.metadata.get("pattern") == "LACBED"


def temview_profile(per_px: float, kv: float, shape) -> dict:
    """The camera of the TEM-view twin: straight, not mirrored. The errors are those that the twin hides."""
    return dict(name="TEM-view twin", kv=kv, per_px=per_px, shape=list(shape), law="gnomonic", half_field_px=min(shape) / 2 * 0.89, beta_known=True, favoured_mirrored=None,
                cases=[dict(mirrored=False, rotation_deg=0.0, scale=1.0)], sigma_rotation_deg=0.35, sigma_scale=0.006, extra_error_deg=0.05)


def detect(q: Loaded, disk_px=None, beam=None, crystal=None, per_px=None, kv=None) -> Detection:
    """crystal, per_px (1/nm, of the full image) and kv are used for LACBED only."""
    if is_lacbed(q):
        b, bands, poles = edge_pairs.detect(q.img, beam, crystal if per_px and kv else None, per_px and per_px * q.bin, kv)
        if not poles or poles[0].confidence < 0.1:                  # a guess would only mislead
            bands, poles = [], []
        return Detection(b, 0.3, bands, poles, beam is not None)
    if beam is None:
        b, s, _ = find_beam_center(q.img, disk_px)
    else:
        b, s = np.asarray(beam, float), 0.7
    bands, _ = detect_bands(q.img, b)
    return Detection(b, float(s), bands, find_poles(bands, q.img.shape, b), beam is not None)


def pole_at(det: Detection, xy) -> Pole:
    """A pole chosen by hand: the bands that pass within 4 px of the point, or the bare point."""
    p = np.asarray(xy, float) - det.beam
    near = [b for b in det.bands if abs(b.offset(p)) < 4]
    if len(near) >= 3:
        x, cov, chi = _fit(near, p, 0.8)
        if np.hypot(*(x - p)) < 6:
            return Pole(x, cov, near, chi, 0.6)
    return Pole(p, np.eye(2) * 2.0 ** 2, near, float("nan"), 0.5)


def measure(q: Loaded, det: Detection, per_px, kv, profile=None, crystal: Crystal | None = None, stage=None, limits=None, pick: Pole | None = None) -> Measurement:
    """per_px: 1/nm per original pixel. stage: dict with alpha and beta."""
    k = per_px * q.bin
    plain = Camera(k, kv)
    cams = cameras(profile, k, kv)
    half = (profile or {}).get("half_field_px", 256) / (1 if q.bin == 1 else q.bin)
    half = min(half, min(q.img.shape) / 2)
    first = cams[0][1] if cams else plain
    cand, best, top = [pick] if pick is not None else det.poles[:N_POLES], None, -np.inf
    for p in cand:
        sol = _index(p, crystal, first, half)
        z = zone_at(sol[0].R, crystal, first.vector(p.displacement)) if sol else None
        s = sol[0].score if sol else 0.0
        v = p.confidence ** 0.25 * ((s if z else 0.35 * s) if sol else (0.2 if crystal else 1.0))
        far = float(deg(np.arccos(np.clip(plain.vector(p.displacement * first.scale)[2], -1, 1))))
        rank = v * np.exp(-(max(0.0, far - NEAR) / NEAR_WIDTH) ** 2)         # wanted is the zone axis at the beam, not a neighbour 15 or 20 degrees away
        if rank > top:
            best, top = (float(v), p, sol, z), rank
    if best is None:
        return Measurement(None, [], 0, 0, None, None, [], NO_AXIS if is_lacbed(q) else "No three bands meet in one point. Tilt along a visible band, or set the pole by hand.")
    v, p, sol, z = best
    d, s = p.displacement, float(np.hypot(p.sigma, det.beam_sigma))
    if z:
        z = _usual_names(sol[0], crystal, z)
    n = plain.vector(d * first.scale)
    tot = float(deg(np.arccos(np.clip(n[2], -1, 1))))
    m = Measurement(p, sol[0].hkl if sol else [None] * len(p.bands), sol[0].score if sol else 0.0, v, tot, float(deg(s * k * plain.wavelength)), [], by_hand=pick is not None, zone=z[0] if z else None)
    if v < MIN_QUALITY and pick is None:
        m.problem = "The pole is uncertain. Check the red ✕ before you use the tilt."
    for i, (label, cam) in enumerate(cams):
        so = sol if i == 0 else _index(p, crystal, cam, half)
        n = cam.vector(d)
        zi = z if i == 0 else zone_at(so[0].R, crystal, n) if so else None
        if zi and i:
            zi = _usual_names(so[0], crystal, zi)
        c = Case(label, cam, n, float(deg(np.arccos(np.clip(n[2], -1, 1)))), R=so[0].R if so else None, zone=zi)
        if stage and stage.get("alpha") is not None and stage.get("beta") is not None:
            _answer(c, d, s, stage, limits or TiltLimits(), profile)
        m.cases.append(c)
    return m


def _index(p, crystal, cam, half):
    if crystal is None or len(p.bands) < 3:
        return []
    return [o for o in index_bands(p.bands, crystal, cam, half, 1.8) if sum(h is not None for h in o.hkl) >= 3]


def _usual_names(sol, crystal, zone):
    """Cubic crystals: of all equivalent ways to name the bands take the one where the pole is the plain zone, [0 1 1] and not [-1 0 1].
    The geometry is the same, but the same band then has the same name in every image."""
    if not crystal.is_cubic:
        return zone
    ok = [(tuple(int(v) for v in np.rint(S @ zone[0])), k) for k, S in enumerate(crystal.rotations) if np.all(np.rint(S @ zone[0]) >= 0)]
    if not ok:
        return zone
    uvw, k = min(ok)
    S = crystal.rotations[k]

    def name(h):
        if h is None:
            return None
        v = tuple(int(i) for i in np.rint(S @ np.asarray(h, float)))
        return v if next(i for i in v if i) > 0 else tuple(-i for i in v)
    sol.R, sol.hkl = sol.R @ S.T, [name(h) for h in sol.hkl]
    return uvw, zone[1]


def band_list(m: Measurement, crystal: Crystal) -> list[dict]:
    """The bands through the pole. angle: direction in the image, 0 to the right, counter-clockwise. d in angstrom."""
    out = []
    for b, h in zip(m.pole.bands, m.hkl):
        out.append(dict(hkl=h, d=None if h is None else 10 / float(np.linalg.norm(crystal.B_rec @ np.asarray(h, float))), angle=float((90 - deg(b.theta)) % 180)))
    return sorted(out, key=lambda r: (r["hkl"] is None, r["d"] and -r["d"]))


def hkl_text(h, brackets="()") -> str:
    return "not named" if h is None else brackets[0] + " ".join(map(str, h)).replace("-", "−") + brackets[1]


def _answer(c: Case, d, s, stage, limits, profile):
    Y = rad([stage["alpha"], stage["beta"]])

    def on(d, cam):
        r = solve(STAGE.R(*Y).T @ cam.vector(d), STAGE, limits, Y)
        return r, np.array([r.alpha, r.beta])

    c.result, x = on(d, c.camera)
    J = [(on(d + e, c.camera)[1] - x) * s for e in np.eye(2)]
    J.append((on(d, c.camera.with_(rotation=c.camera.rotation + 1e-3))[1] - x) / 1e-3 * rad(profile.get("sigma_rotation_deg") or 0))
    J.append((on(d, c.camera.with_(scale=c.camera.scale * 1.001))[1] - x) / 1e-3 * (profile.get("sigma_scale") or 0))
    c.sigma = tuple(np.hypot(deg(np.sqrt(np.sum(np.square(J), 0))), profile.get("extra_error_deg", 0.07)))


def other_zones(case: Case, crystal: Crystal, uvw, stage, limits: TiltLimits) -> list[dict]:
    Y = tuple(rad([stage["alpha"], stage["beta"]]))
    U = holder_orientation(case.R, STAGE, *Y)
    return [dict(zone=t.uvw, away=float(deg(t.angle_from_beam)), alpha=float(deg(t.result.alpha)), beta=float(deg(t.result.beta)), ok=t.result.status == "ok",
                 why=t.result.note) for t in navigate(U, crystal, uvw, STAGE, limits, Y)]


def add_crystal(cif) -> tuple[Crystal, str]:
    """Copy a CIF file into the folder "crystals": (crystal, remark). Nothing is copied if the program cannot use the file."""
    cif = Path(cif)
    cr = Crystal(cif)
    if cr.st.cell.volume > MAX_CELL:
        raise ValueError(f"The unit cell ({cr.st.cell.volume / 1000:.0f} nm³) is too large. Its bands lie too close together to be told apart.")
    if not cr.band_planes(INV_D_MAX, MIN_F):                         # kept for the first use, so nothing waits later
        raise ValueError("No bands can be calculated from this file.")
    to = CRYSTALS / (cif.stem + ".cif")
    if to.exists() and to.read_bytes() != cif.read_bytes():
        raise ValueError(f"The list already has another crystal called {cif.stem}. Rename your file and add it again.")
    if not to.exists():
        CRYSTALS.mkdir(exist_ok=True)
        to.write_bytes(cif.read_bytes())
    cr.path = to
    return cr, "The file stores no symmetry (P 1), so equivalent zone axes are not recognised." if cr.sg.number == 1 else ""


def zone_name(uvw, crystal=None) -> str:
    """Cubic crystals: the family name, because equivalent axes look the same."""
    if uvw is None:
        return "not identified"
    v = sorted(abs(i) for i in uvw) if crystal is None or crystal.is_cubic else uvw
    return "[" + " ".join(map(str, v)) + "]"


def limits_from(a: float, b: float) -> TiltLimits:
    return TiltLimits((-rad(a), rad(a)), (-rad(b), rad(b)))


# ------------------------------------------------------------------ calibration
def on_axis(profile, row) -> list[tuple[str, np.ndarray]]:
    """The on-axis setting that one pattern predicts, for every open camera case."""
    out = []
    for label, cam in cameras(profile, row["per_px"], row["kv"]):
        Y = rad([row["alpha"], row["beta"]])
        r = solve(STAGE.R(*Y).T @ cam.vector((row["dx"], row["dy"])), STAGE, limits_from(89, 89), Y)
        out.append((label, deg([r.alpha, r.beta])))
    return out


def calibrate_camera(rows: list[dict], name: str, law: str = "gnomonic", base: dict | None = None) -> dict:
    """rows: alpha, beta (deg), dx, dy (px, right and up), per_px, kv, shape. Returns profile, per-row residuals and a plain report."""
    if len(rows) < 3:
        raise ValueError("At least 3 patterns from the same spot are needed, better 13.")
    k, kv = np.array([r["per_px"] for r in rows]), np.array([r["kv"] for r in rows])
    if np.ptp(k) > 0.03 * k.mean() or np.ptp(kv) > 1 or len({tuple(r["shape"]) for r in rows}) > 1:
        raise ValueError("The patterns have different scales, voltages or image sizes. Calibrate each camera setting separately.")
    Y, D = np.array([(r["alpha"], r["beta"]) for r in rows], float), np.array([(r["dx"], r["dy"]) for r in rows], float)
    tilts = []                                             # repeats and copies of one image are not independent evidence
    for y in Y:
        if all(np.hypot(*(y - t)) > 0.3 for t in tilts):
            tilts.append(y)
    if len(tilts) < 3:
        raise ValueError(f"These {len(rows)} patterns have only {len(tilts)} different tilt{'s' if len(tilts) > 1 else ''}. At least 3 different tilts are needed, otherwise the fit looks perfect without being tested.")
    if np.ptp(Y, 0).max() < 1:
        raise ValueError("The tilts are almost the same. Change alpha and beta by at least 2 degrees between patterns.")
    cam = Camera(float(k.mean()), float(kv.mean()), law=law)
    F = {m: fit("physical", D, rad(Y), cam, STAGE, m, with_loo=len(rows) >= 5) for m in (False, True)}
    best = min(F, key=lambda m: F[m].rss)
    both, ratio = design_report(Y)["both_axes"], F[not best].rms_px / max(F[best].rms_px, 0.2)
    known = bool(both and len(tilts) >= 4 and ratio > 3)
    use = [best] if known else [False, True]
    f = F[best]
    wide = max(1.0, 0.7 / max(f.rms_px / np.sqrt(2) * np.sqrt(2 * len(rows) / max(2 * len(rows) - 4, 1)), 1e-12))      # a pole is never known better than 0.7 px
    sg = lambda n, g: float(g(f.sigma[n]) * wide) if np.isfinite(f.sigma[n]) else None
    p = dict(name=name, kv=float(kv.mean()), per_px=float(k.mean()), shape=list(rows[0]["shape"]), law=law, n_tilts=len(tilts), disk_mrad=(base or {}).get("disk_mrad"),
             half_field_px=(base or {}).get("half_field_px", 256), beta_known=known, favoured_mirrored=None,
             cases=[dict(mirrored=m, rotation_deg=float(deg(F[m].params["phi"])), scale=float(F[m].params["scale"])) for m in use],
             sigma_rotation_deg=sg("phi", deg), sigma_scale=sg("scale", float), note=f"From {len(rows)} patterns: " + ", ".join(r.get("file", "?") for r in rows)[:400])
    per_deg = float(deg(cam.wavelength * cam.per_px))
    rep = [f"{len(rows)} patterns, alpha {Y[:, 0].min():+.2f} to {Y[:, 0].max():+.2f}°, beta {Y[:, 1].min():+.2f} to {Y[:, 1].max():+.2f}°."]
    rep.append(f"Typical error {f.rms_px:.1f} px = {f.rms_px * per_deg:.2f}°" + (f"; {np.sqrt(np.mean(np.sum(f.loo ** 2, 1))) * per_deg:.2f}° for a pattern left out of the fit." if len(f.loo) else "."))
    if known:
        rep.append(f"The camera is {'mirrored' if best else 'not mirrored'}: the other case fits {ratio:.0f} times worse. Alpha and beta are calibrated.")
    elif not both:
        rep.append("Only one tilt axis was changed enough. The data cannot tell whether the camera is mirrored, so every result will show two answers. "
                   "Add one pattern from the same spot with the other tilt changed by 2° or more.")
    else:
        rep.append("The two camera cases fit almost equally well. Results will show two answers. Check that all patterns come from the same spot.")
    if f.rms_px * per_deg > 0.3:
        rep.append("The error is large: some patterns probably come from another spot, or a pole is wrong. Remove the rows with large errors and repeat.")
    if not 0.9 < f.params["scale"] < 1.1:
        rep.append(f"The fitted scale is {f.params['scale']:.2f} instead of 1. Check the scale and the tilt readings.")
    return dict(profile=p, residual_deg=(np.hypot(*f.residuals.T) * per_deg).tolist(), report=rep, rms_deg=f.rms_px * per_deg, on_axis=deg([f.params["alpha0"], f.params["beta0"]]).tolist(), known=known)


def decide_mirror(rows: list[dict], profile: dict) -> dict:
    """With a camera known except for the mirror, two patterns of ONE spot with different beta are enough."""
    if not profile or len(profile["cases"]) < 2:
        raise ValueError("The mirror of this camera is already decided.")
    if len(rows) < 2 or np.ptp([r["beta"] for r in rows]) < 1:
        raise ValueError("Two patterns from the same spot are needed, with beta changed by 1° or more, better 2°.")
    on = [on_axis(profile, r) for r in rows]
    spread = {}
    for i, (label, _) in enumerate(on[0]):
        P = np.array([o[i][1] for o in on])
        spread[label] = float(max(np.hypot(*(a - b)) for a in P for b in P))
    good, bad = sorted(spread, key=spread.get)
    ok = spread[good] < 0.5 and spread[bad] > 3 * spread[good] and spread[bad] > 1
    text = "; ".join(f"{k.lower()}: the on-axis settings differ by {v:.2f}°" for k, v in spread.items())
    p = None
    if ok:
        p = dict(profile, cases=[c for c in profile["cases"] if c["mirrored"] == (good == "Camera mirrored")], beta_known=True, favoured_mirrored=None)
    return dict(decided=ok, label=good, spread=spread, text=text, profile=p)


# ------------------------------------------------------------------ records
LOG = ["saved", "file", "alpha_deg", "beta_deg", "kv", "scale_inv_nm_per_px", "camera", "crystal", "pole_right_px", "pole_up_px", "total_deg", "zone", "bands", "quality",
       "case", "set_alpha_deg", "set_beta_deg", "sigma_alpha_deg", "sigma_beta_deg"]


def append_log(rows: list[dict], f: Path) -> None:
    f.parent.mkdir(exist_ok=True)
    new, names = not f.exists(), LOG
    if not new:                                            # a log of an earlier version has other columns: keep its order
        with open(f, newline="", encoding="utf-8-sig") as fh:
            names = next(csv.reader(fh), None) or LOG
    with open(f, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as fh:
        w = csv.DictWriter(fh, names, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
