"""El registro debe recuperar una transformación conocida (rotación, espejo, desplazamiento y desfase en z)."""
import numpy as np
from scipy import ndimage as ndi

from afmstruct.score import register, zncc


def _shape(n=90):
    y, x = np.mgrid[:n, :n] - n / 2
    return (np.exp(-((y - 8) ** 2 + (x + 4) ** 2) / 90) + 0.7 * np.exp(-((y + 12) ** 2 + (x - 10) ** 2) / 40)
            + 0.5 * np.exp(-((y + 2) ** 2 + (x + 18) ** 2) / 25))


def test_zncc_invariant_to_scale_and_offset():
    a = _shape()
    assert zncc(a, 3.2 * a - 7.0) > 0.999999 and abs(zncc(a, -a) + 1) < 1e-9


def test_register_recovers_known_transform():
    base = _shape()
    z_sim = np.arange(12) * 0.1
    sim = np.stack([base * np.exp(-k / 6) - 0.02 * k * base ** 2 for k in range(12)])       # contraste que cambia con z
    z_exp = 37.0 + np.array([0.0, 0.2, 0.4])
    true_i0, ang = 3, 40.0
    src = sim[:, :, ::-1]                                                                    # espejo
    rot = ndi.rotate(src, ang, axes=(2, 1), reshape=True, order=1, mode="nearest")
    exp = np.stack([rot[true_i0 + 2 * j] for j in range(3)])[:, 20:100, 15:110] * 2.5 + 1.0  # recorte, escala, offset
    exp = exp + np.random.default_rng(0).normal(0, 0.005, exp.shape)
    r = register(exp, z_exp, sim, z_sim, angles=range(0, 360, 10))
    assert r.mirror is True and r.angle_deg == ang and r.z0_index == true_i0
    assert r.score > 0.99
    wrong = register(exp, z_exp, sim, z_sim, angles=range(0, 360, 10), mirrors=(False,))
    assert wrong.score < r.score - 0.02


def test_apply_pose_reproduces_register_output_and_tracks_a_marker():
    """apply_pose con la pose de register devuelve la misma pila; y un marcador puesto en la simulación cae donde debe."""
    from afmstruct.score import apply_pose
    base = _shape()
    z_sim = np.arange(12) * 0.1
    sim = np.stack([base * np.exp(-k / 6) for k in range(12)])
    z_exp = 5.0 + np.array([0.0, 0.2, 0.4])
    rot = ndi.rotate(sim[:, :, ::-1], 30.0, axes=(2, 1), reshape=True, order=1, mode="nearest")
    exp = np.stack([rot[2 + 2 * j] for j in range(3)])[:, 18:98, 12:104]
    r = register(exp, z_exp, sim, z_sim, angles=range(0, 360, 10))
    again = apply_pose(sim, z_sim, z_exp, r, exp.shape[1:])
    assert np.allclose(again, r.sim_matched)
    marker = np.zeros_like(sim); yy, xx = np.unravel_index(base.argmax(), base.shape); marker[:, yy, xx] = 1.0
    m = apply_pose(marker, z_sim, z_exp, r, exp.shape[1:], fill="constant")[0]
    assert np.hypot(*(np.array(np.unravel_index(m.argmax(), m.shape)) - np.array(np.unravel_index(exp[0].argmax(), exp[0].shape)))) <= 2
