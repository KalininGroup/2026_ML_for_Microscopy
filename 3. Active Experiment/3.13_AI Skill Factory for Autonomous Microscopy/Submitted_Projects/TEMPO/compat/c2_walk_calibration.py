"""FACTORY-SIDE development probe: measure the C2 intensity-walk target on the deployed twin.

Runs in the simulator environment (needs mlm3 + AutoScript client). It uses the twin's ground truth
(``twin.metrics`` -> ``c2Aperture``) which the challenge allows *during development only*; nothing here is
shipped in a skill.

Model:  walk(x) = G (x - x*) + b0      (walk: nm of beam motion per unit intensity, image frame; x: aperture um)
        c2Aperture(x) = |x - x*| / 20 um   (twin unit, see EDMORE handlers: 20 um = 1)
For each seed it (1) prepares the official C2 task, (2) runs the same vendor centering as the skill, (3) measures
the walk at a 3x3 grid of aperture positions (+-2 um) with the skill's own disc/slope estimator, (4) fits x* from
the truth metric (factory side), and G, b0 from the walk. b0 is the walk a *centred* aperture shows, i.e. the
target the skill must drive to. Output: JSON on stdout.

usage: python c2_walk_calibration.py MLM3_DIR PORT SEEDS SKILL_FILE
"""
import importlib.util
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from mlm3 import skills as S  # official grader module (prepare / metrics)
from autoscript_tem_microscope_client.structures import RunApertureCenteringSettings, RunBeamCenteringSettings, Point
from autoscript_tem_microscope_client.enumerations import CameraType

spec = importlib.util.spec_from_file_location("c2skill", sys.argv[4])
c2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c2)
m = S.connect(int(sys.argv[2]))
INT = [.434, .454, .474, .484, .504, .524]
out = []
for seed in [int(s) for s in sys.argv[3].split(",")]:
    S.prepare(m, "center_c2_aperture", seed)
    m.auto_functions.run_aperture_centering(RunApertureCenteringSettings('C2', 1e-9, [], 16, True, False, False))
    m.auto_functions.run_beam_centering(RunBeamCenteringSettings(maximum_iterations=12, maximum_allowed_distance=1e-9, beam_diameter_change_allowed=True))
    m.detectors.screen.insert()
    mag = m.optics.magnification
    mag.value = min(mag.available_values, key=lambda v: abs(v.nominal - 10000))
    ap = m.optics.aperture_mechanisms.C2
    p0 = np.array([ap.position.x, ap.position.y]) * 1e6
    rows = []
    for dx in (-2, 0, 2):
        for dy in (-2, 0, 2):
            x = p0 + [dx, dy]
            ap.position = Point(x=float(x[0] * 1e-6), y=float(x[1] * 1e-6))
            samples = []
            for i in INT:
                m.optics.intensity = i - .004
                m.optics.intensity = i
                im = m.acquisition.acquire_camera_image(CameraType.FLUCAM, 512, .35)
                c = c2.disc(im.data, im.metadata.binary_result.pixel_size.x * 1e9)
                if c is not None:
                    samples.append((i, c))
            try:
                beta = c2.slope(samples)
            except ValueError:
                continue
            rows.append(dict(x_um=x.tolist(), walk=beta.tolist(), metric=S.metrics(m)["c2Aperture"]))
    X = np.array([r["x_um"] for r in rows]); W = np.array([r["walk"] for r in rows]); D = np.array([r["metric"] for r in rows]) * 20.0
    # |x - x*|^2 = D^2  ->  -2 x.x* + |x*|^2 = D^2 - |x|^2   (linear in x*, |x*|^2)
    A = np.column_stack([-2 * X, np.ones(len(X))]); xs = np.linalg.lstsq(A, D ** 2 - (X ** 2).sum(1), rcond=None)[0][:2]
    B = np.column_stack([X - xs, np.ones(len(X))]); coef = np.linalg.lstsq(B, W, rcond=None)[0]
    G, b0 = coef[:2].T, coef[2]
    resid = float(np.sqrt(np.mean((B @ coef - W) ** 2)))
    out.append(dict(seed=seed, n_points=len(rows), centre_um=xs.tolist(), gain_nm_per_um=G.tolist(), walk_at_centre=b0.tolist(),
                    fit_rms_nm=resid, metric_fit_rms_um=float(np.sqrt(np.mean((np.linalg.norm(X - xs, axis=1) - D) ** 2)))))
b = np.array([o["walk_at_centre"] for o in out]); g = np.array([o["gain_nm_per_um"] for o in out])
print(json.dumps(dict(per_seed=out, walk_target_median=np.median(b, 0).tolist(), gain_median=np.median(g, 0).tolist()), indent=1))
