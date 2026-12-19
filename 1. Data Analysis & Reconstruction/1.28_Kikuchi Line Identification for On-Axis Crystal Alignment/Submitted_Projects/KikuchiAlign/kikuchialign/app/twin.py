"""Digital twins: a virtual microscope with the FluCam (`Twin`, our own patterns) or with TEM-view (`TemViewTwin`, LACBED).

`Twin`: a virtual microscope with the FluCam. It knows the true tilt of the lamella, the rest of the program does not.

The images are GEOMETRICAL simulations (band positions and widths are right, brightness is simplified). They are not dynamical CBED.
Hidden from the analysis: orientation of the lamella, small errors of camera rotation and scale, backlash and noise of the stage, slightly
skewed tilt axes, position of the beam on the camera. Nothing here can move a real microscope.
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tifffile

from kikuchialign.controller.alignment_controller import Observation, Settings, align
from kikuchialign.controller.safety_constraints import Safety
from kikuchialign.digital_twin.diffraction_simulator import PatternSettings, simulate
from kikuchialign.digital_twin.microscope_model import Hidden, VirtualMicroscope
from kikuchialign.mechanics.rotation_model import StageRotation
from kikuchialign.optics.detector_projection import Camera

from . import engine as E

TEMVIEW = E.ROOT / "temview" / "pattern.mjs"
IMAGES = E.ROOT / "twin_images"
LIMIT = 30.0                                                    # deg
rad, deg = np.radians, np.degrees


class Twin(VirtualMicroscope):
    """One lamella in the virtual holder."""
    label, reach = "", 4.0                                       # reach: how far off axis a series goes, deg
    extra: dict = {}

    def __init__(self, crystal, profile, off_axis=None, mirrored=False, seed=None, folder=None):
        rng = np.random.default_rng(seed)
        self.crystal, self.profile, self.n = crystal, profile, 0
        self.on = rad(rng.uniform(-6, 6, 2))                      # true on-axis setting
        case = next(c for c in profile["cases"] if c["mirrored"] == mirrored)
        self.cam = Camera(profile["per_px"], profile["kv"], rad(case["rotation_deg"] + rng.normal(0, 0.35)), mirrored, case["scale"] * (1 + rng.normal(0, 0.006)), profile["law"])
        stage = StageRotation.with_skew(rad(rng.normal(0, 0.5)))
        z = crystal.direction((0, 1, 1))
        e1 = np.cross(z, crystal.direction((1, 0, 0))); e1 /= np.linalg.norm(e1)
        a, e2 = rng.uniform(0, 2 * np.pi), np.cross(z, e1)
        U = stage.R(*self.on).T @ np.array([np.cos(a) * e1 + np.sin(a) * e2, -np.sin(a) * e1 + np.cos(a) * e2, z])
        size, q = rad(rng.uniform(2, 5) if off_axis is None else off_axis), rng.uniform(0, 2 * np.pi)
        start = rad(np.round(deg(self.on + size * np.array([np.cos(q), np.sin(q)])), 2))
        super().__init__(Hidden(U=U, zone=z, stage=stage, stage_noise=rad(0.02), backlash=rad(0.05)), start, rng)
        self.folder = Path(folder) if folder else IMAGES / f"lamella_{datetime.now():%Y%m%d_%H%M%S_%f}"

    def image(self) -> np.ndarray:
        h, w = self.profile["shape"]
        s = PatternSettings(shape=(h, w), beam_xy=tuple(np.array([w, h]) / 2 + self.rng.uniform(-6, 6, 2)), convergence_rad=self.profile["disk_mrad"] / 1e3,
                            dose=1000.0, flucam=True)
        return np.clip(simulate(self.crystal, self.h.stage.R(*self.real) @ self.h.U, self.cam, s, self.rng), 0, 65535).astype(np.uint16)

    def truth(self) -> dict:
        return dict(on_axis_alpha=float(deg(self.on[0])), on_axis_beta=float(deg(self.on[1])), off_axis=float(deg(self.true_residual())))

    def save(self) -> Path:
        """One image as TIFF. Scale and voltage are in the file, alpha and beta in its name, the truth only in truth.csv."""
        self.folder.mkdir(parents=True, exist_ok=True)
        self.n += 1
        a, b = deg(self.stage())
        f = self.folder / f"SIMULATED {self.label}{self.n:02d} alpha_{a:+.2f}_beta_{b:+.2f}.tif"
        note = dict(material=self.crystal.name, voltage_kV=self.profile["kv"], reciprocal_sampling_inv_nm=self.profile["per_px"], note="SIMULATED by the KikuchiAlign digital twin, not a measurement", **self.extra)
        tifffile.imwrite(f, self.image(), description=json.dumps(note), metadata=None)
        t, log = self.truth(), self.folder / "truth.csv"
        new = not log.exists()
        with open(log, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["file", "alpha", "beta", "true_on_axis_alpha", "true_on_axis_beta", "true_angle_to_beam"])
            w.writerow([f.name, f"{a:.2f}", f"{b:.2f}", *(f"{v:.3f}" for v in t.values())])
        return f

    def go(self, alpha: float, beta: float) -> None:
        """Degrees, rounded to 0.01 like a stage display."""
        a, b = round(float(alpha), 2), round(float(beta), 2)
        if not (np.isfinite(a) and np.isfinite(b)) or max(abs(a), abs(b)) > LIMIT:
            raise ValueError(f"The virtual holder moves between −{LIMIT:.0f}° and +{LIMIT:.0f}°.")
        self.move(*rad([a, b]))


# ------------------------------------------------------------------ TEM-view
def node() -> str:
    """Node.js runs the TEM-view code. launch.bat installs it together with the Python packages."""
    try:
        import nodejs_wheel
        root = Path(nodejs_wheel.__file__).parent
        for f in (root / "node.exe", root / "bin" / "node"):
            if f.is_file():
                return str(f)
    except ImportError:
        pass
    found = shutil.which("node")
    if not found:
        raise RuntimeError("TEM-view needs Node.js, which is not installed yet. Close the program and start launch.bat again with internet access.")
    return found


def temview_pattern(crystal, tilt_xy, kv, kind="lacbed", alpha_mrad=70.0, size=512, thickness_nm=100.0):
    """One pattern computed by TEM-view (Roberto dos Reis, see temview/NOTICE.txt): (image, half width in rad). tilt_xy in deg."""
    if not crystal.is_cubic:
        raise ValueError("The TEM-view patterns are for cubic crystals only.")
    if not TEMVIEW.is_file():
        raise RuntimeError("The folder temview is missing. Choose 'Our simulation', or download the complete repository again.")
    sites = [[*(float(v) % 1.0 for v in s.fract.tolist()), s.element.atomic_number] for s in crystal.st.get_all_unit_cell_sites()]
    ask = dict(kind=kind, tilt_x=float(tilt_xy[0]), tilt_y=float(tilt_xy[1]), kV=kv, thickness_nm=thickness_nm, alpha_mrad=alpha_mrad, size=size,
               a=float(crystal.st.cell.a), basis=sites, name=crystal.name)
    hide = dict(creationflags=subprocess.CREATE_NO_WINDOW) if sys.platform == "win32" else {}
    r = subprocess.run([node(), str(TEMVIEW)], input=json.dumps(ask).encode(), capture_output=True, timeout=120, **hide)
    if r.returncode or b"\n" not in r.stdout:
        raise RuntimeError("TEM-view did not answer. " + r.stderr.decode(errors="replace").strip()[-300:])
    head, data = r.stdout.split(b"\n", 1)
    h = json.loads(head)
    return np.frombuffer(data, "<f4").reshape(h["size"], h["size"]), float(h["half_rad"])


class TemViewTwin(Twin):
    """The same virtual holder, but the pattern is a large-angle CBED pattern computed by TEM-view."""
    label, reach = "TEM-view ", 5.0
    extra = dict(pattern="LACBED", source="TEM-view, R. dos Reis, doi.org/10.5281/zenodo.24124292", convergence_mrad=70)
    HALF = 0.0784                                                # rad, half width of the picture: 1.12 x 70 mrad

    def __init__(self, crystal, kv=300.0, off_axis=None, seed=None, folder=None, size=512):
        per_px = 2 * self.HALF / size / E.wavelength_nm(kv)
        super().__init__(crystal, E.temview_profile(per_px, kv, (size, size)), 2.0 if off_axis is None else off_axis, False, seed, folder)

    def _pattern(self):
        """TEM-view draws the crystal in a fixed direction: turn the tilt into its frame and the picture back."""
        M = self.h.stage.R(*self.real) @ self.h.U
        n = M @ self.h.zone
        pole = n[:2] / n[2]
        a = M @ self.crystal.direction((0, 1, -1))                # its picture has this direction to the right
        f = np.arctan2(a[1], a[0])
        c, s = np.cos(f), np.sin(f)
        own = np.array([[c, s], [s, -c]])                         # lab (right, up) -> its (right, down)
        img, half = temview_pattern(self.crystal, -deg(own @ pole), self.profile["kv"])
        return img, half, own

    def image(self) -> np.ndarray:
        img, half, own = self._pattern()
        h, w = self.profile["shape"]
        y, x = np.mgrid[:h, :w].astype(float)
        b = np.array([w, h]) / 2 - 0.5 + self.rng.uniform(-4, 4, 2)
        v = self.cam.vector(np.stack([x - b[0], b[1] - y], -1))
        p = (v[..., :2] / v[..., 2:]) @ own.T                     # angle at every camera pixel, in its frame
        k = (p / half + 1) / 2 * img.shape[0] - 0.5
        out = cv2.remap(np.asarray(img, np.float32), k[..., 0].astype(np.float32), k[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
        return self.rng.poisson(np.clip(out / max(float(img.max()), 1e-9), 0, 1) * 500 + 2).astype(np.uint16)      # 500 electrons in the brightest pixel


def series(twin: Twin, n: int, stop=lambda: False, show=lambda k, f: None) -> list[Path]:
    """n images of the same lamella at different known tilts, both alpha and beta changed."""
    out, c = [], deg(twin.on)
    for k in range(n):
        if stop():
            break
        while np.hypot(*(step := twin.rng.uniform(-twin.reach, twin.reach, 2))) > twin.reach * (1.5 if not twin.label else 1):
            pass
        twin.go(*np.clip(c + step, -LIMIT, LIMIT))
        out.append(twin.save())
        show(k, out[-1])
    return out


def find_angles(path, profile, crystal) -> E.Measurement:
    """The same steps as in the window."""
    q = E.load(path)
    k, kv = q.per_px.value, q.kv.value
    d = E.detect(q, None if E.is_lacbed(q) else profile["disk_mrad"] / 1e3 / (E.wavelength_nm(kv) * k * q.bin), None, crystal, k, kv)
    return E.measure(q, d, k, kv, profile, crystal, {n: v.value for n, v in q.stage.items()}, E.limits_from(LIMIT, LIMIT))


def run_loop(twin: Twin, show=lambda text, path: None, stop=lambda: False) -> dict:
    """Closed loop: image, angles, move, until the pole is within 0.15 degrees of the beam."""
    class Stopped(Exception):
        pass

    cam = E.cameras(twin.profile, twin.profile["per_px"], twin.profile["kv"])[0][1]      # what the program believes
    moves = [0]

    class Eyes:
        stage = staticmethod(twin.stage)

        @staticmethod
        def observe():
            if stop():
                raise Stopped
            f = twin.save()
            m = find_angles(f, twin.profile, twin.crystal)
            a, b = deg(twin.stage())
            show(f"Image {twin.n}: α {a:+.2f}°, β {b:+.2f}°, " + ("no clear pole" if m.pole is None else f"measured {m.total:.2f}° off axis"), f)
            if m.pole is None:
                return Observation(None, problem=m.problem, quality=0.0)
            return Observation(m.pole.displacement, float(m.pole.sigma), m.quality, m.problem)

        @staticmethod
        def move(alpha, beta):
            twin.go(*deg([alpha, beta]))
            moves[0] += 1
            show(f"   Move {moves[0]}: set α {deg(alpha):+.2f}°, β {deg(beta):+.2f}°", None)

    try:
        r = align(Eyes, cam, E.STAGE, Safety(tilt=E.limits_from(LIMIT, LIMIT)), Settings(dry_run=False))
    except Stopped:
        show("Stopped.", None)
        return dict(status="stopped", moves=moves[0], final=twin.truth()["off_axis"], learned=False)
    if r.recalibrated:
        show("The pattern did not move as expected, so the program learned the true direction.", None)
    final = twin.truth()["off_axis"]
    show((f"On the zone axis after {moves[0]} move{'' if moves[0] == 1 else 's'}." if r.status == "aligned" else f"Not reached: {r.reason}") + f" True remaining angle: {final:.2f}°.", None)
    return dict(status=r.status, moves=moves[0], final=final, learned=r.recalibrated)
