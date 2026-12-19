"""Prototype: linearised inverse problem  observables -> hidden parameters.

SCRIPT DE INVESTIGACIÓN — no forma parte del pipeline de producción ni de la
entrega.  Solo usa semillas de práctica (seed < 1000), para las que el reto
oficial expone ``truth()``; nunca se ejecuta contra el servidor de evaluación.
Compara tres variantes del observable de log-magnificación:

  parax  : the oracle's own observables() (what the challenge defines)
  medida : the period measured by measure.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from mlm3.column_oracle.identifiability import NOISE, NominalModel

HERE = Path(__file__).resolve().parent
PICKS = ("logM", "rot", "cam")


def settings_from_manifest(path: Path) -> list[dict]:
    man = json.loads(path.read_text())
    return [r["commands"] for r in man["images"]]


def apply(model: NominalModel, commands: dict) -> None:
    model.reset()
    for name, value in commands.get("lens", {}).items():
        model.set_lens(name, value)
    for name, value in commands.get("deflector", {}).items():
        model.set_deflector(name, *value)


def observable_vector(model: NominalModel, commands: dict) -> np.ndarray:
    apply(model, commands)
    y, _ = model.observables()
    return y


def build(commands: list[dict], params: list[tuple], step: float = 1e-3):
    model = NominalModel("L1")
    y0 = np.array([observable_vector(model, c) for c in commands])
    jac = np.zeros((len(commands), y0.shape[1], len(params)))
    for j, (name, key) in enumerate(params):
        model.set_params({(name, key): model.base[(name, key)] + step})
        yp = np.array([observable_vector(model, c) for c in commands])
        model.set_params({(name, key): model.base[(name, key)] - step})
        ym = np.array([observable_vector(model, c) for c in commands])
        model.set_params({(name, key): model.base[(name, key)]})
        jac[:, :, j] = (yp - ym) / (2 * step)
    return y0, jac


def sigma_vector(commands: list[dict]) -> np.ndarray:
    # y = [sx, sy, stilt, swtilt, cx, cy, log r_spec, log a_spec, log r_cam, log M, rot, defocus]
    base = np.array([NOISE["beam_spec_px"] * 1e-5, NOISE["beam_spec_px"] * 1e-5,
                     NOISE["tilt_rad"], NOISE["tilt_rad"],
                     NOISE["beam_cam_m"], NOISE["beam_cam_m"],
                     NOISE["radius_rel"], NOISE["conv_rel"], NOISE["spot_rel"],
                     NOISE["mag_rel"], NOISE["rotation_rad"], NOISE["defocus_m"]])
    return np.tile(base, (len(commands), 1))


def pick(y: np.ndarray) -> np.ndarray:
    if PICKS == "logM":
        return y[..., 9:10]
    if PICKS == "rot":
        return y[..., 10:11]
    return y[..., [4, 5, 9, 10]]


def pick_jac(jac: np.ndarray) -> np.ndarray:
    """Select the observables along the observable axis (axis 1 of (set, obs, param))."""
    if PICKS == "logM":
        return jac[:, 9:10, :]
    if PICKS == "rot":
        return jac[:, 10:11, :]
    return jac[:, [4, 5, 9, 10], :]


def main() -> None:
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "measured"   # measured | parax | logm
    picks = sys.argv[2] if len(sys.argv) > 2 else "cam"
    global PICKS
    PICKS = picks

    man = json.loads((HERE / "outputs" / "run_L1_seed3" / "manifest.json").read_text())
    commands = [r["commands"] for r in man["images"]]
    obs = json.loads((HERE / "outputs" / "observables_L1_seed3.json").read_text())
    shots = obs["shots"]

    model = NominalModel("L1")
    params = sorted((n, k) for n, keys in model.hidden_parameters().items() for k in keys)
    print(f"mode={mode} picks={picks}  {len(params)} parametros, {len(commands)} configuraciones")

    y0, jac = build(commands, params)
    sig = sigma_vector(commands)

    # measured vector, assembled like observables()
    y_meas = y0.copy()
    if mode != "parax":
        for i, s in enumerate(shots):
            if s.get("beam_cam_m"):
                y_meas[i, 4] = s["beam_cam_m"][0]
                y_meas[i, 5] = s["beam_cam_m"][1]
            if s.get("magnification"):
                y_meas[i, 9] = math.log(s["magnification"])
            if s.get("angle_deg") is not None and s.get("period_m"):
                # remove the constant offset of the specimen grating (free nuisance parameter)
                y_meas[i, 10] = math.radians(s["angle_reference_deg"])
        if mode == "logm":                       # keep the model rotation, only replace log M
            y_meas[:, 4:6] = y0[:, 4:6]
            y_meas[:, 10] = y0[:, 10]
        if mode == "cam":                        # keep the model log M, only replace the beam
            y_meas[:, 9] = y0[:, 9]
            y_meas[:, 10] = y0[:, 10]
    # model side: rotation relative to the first setting as well
    y0 = y0.copy()
    y0[:, 10] = y0[:, 10] - y0[0, 10]
    y_meas[:, 10] = y_meas[:, 10] - y_meas[0, 10]

    J = pick_jac(jac)                   # (settings, observables, params)
    r = pick(y_meas - y0)
    s = pick(sig)
    W = 1.0 / s ** 2
    A = np.einsum("skp,skq,sk->pq", J, J, W)
    b = np.einsum("skp,sk,sk->p", J, r, W)
    cov = np.linalg.pinv(A)
    est = cov @ b
    from mlm3.column_oracle import ColumnOracle
    truth = ColumnOracle("L1", 3).truth()
    prior = {"z_mm": 2.0, "half_width_mm": None, "gain": 0.05,
             "gain_mT_per_unit": None, "rotation_deg": None, "hysteresis": 0.002}
    print(f"\n{'parameter':40} {'est':>10} {'truth':>10} {'error':>9} {'prior':>8} {'acc':>6}")
    accs = []
    for j, (name, key) in enumerate(params):
        true = truth[name][key]
        nom = model.public_nominal[name].get(key, 0.0)
        if key == "z_mm":
            sp = 2.0
        elif key == "half_width_mm":
            sp = 0.15 * nom
        elif key == "gain":
            sp = 0.05
        elif key == "gain_mT_per_unit":
            sp = 0.1 * nom
        elif key == "rotation_deg":
            sp = 5.0
        else:
            sp = 0.002
        value = nom + est[j]
        err = value - true
        acc = max(0.0, 1.0 - abs(err) / sp)
        accs.append(acc)
        print(f"{name + '.' + key:40} {value:10.4f} {true:10.4f} {err:9.4f} {sp:8.3f} {acc:6.3f}")
    print(f"\naccuracy media = {np.mean(accs):.3f}")


if __name__ == "__main__":
    main()
