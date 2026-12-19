"""Pruebas sintéticas con respuesta conocida para el alineamiento y el mapa del mínimo de Δf(z)."""
import numpy as np
from scipy import ndimage as ndi

from afmstruct.features import zmin_map
from afmstruct.preprocess import align_stack, noise_estimate, border_mask


def _blob(ny=64, nx=72, cy=30.0, cx=35.0):
    y, x = np.mgrid[:ny, :nx]
    return np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 60.0) + 0.5 * np.exp(-((y - cy - 12) ** 2 + (x - cx + 9) ** 2) / 20.0)


def test_align_recovers_known_drift():
    base = _blob()
    true = np.array([[0, 0], [0.6, -0.4], [1.2, -0.8], [1.8, -1.2]])
    stack = np.stack([ndi.shift(base * (1 - 0.1 * i), -s, order=3, mode="nearest") for i, s in enumerate(true)])
    aligned, shifts = align_stack(stack, upsample=20, smooth_px=1.0)
    assert np.abs(shifts - true).max() < 0.15           # píxeles
    assert np.abs(aligned[-1] / 0.7 - base)[8:-8, 8:-8].max() < 0.05


def test_zmin_recovers_known_minimum_height():
    """Curva tipo Morse por píxel con mínimo en z0(x, y) conocido; pasos de z no uniformes."""
    z = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.1, 1.4, 1.7, 2.0])
    z0 = 0.5 + 0.4 * _blob() / _blob().max()             # mínimo entre 0,5 y 0,9 Å
    u = np.exp(-(z[:, None, None] - z0[None]) / 0.35)
    df = 8.0 * (u ** 2 - 2 * u)                          # mínimo exacto en z = z0, valor -8 Hz
    m = zmin_map(df, z, noise_Hz=0.0, smooth_px=0.0, n_mc=0)
    assert m.valid.all()
    # Sesgo sistemático conocido: la curva es asimétrica y la parábola de 3 puntos se desvía hasta ~0,06 Å
    # donde el paso es de 0,2 Å; con paso de 0,1 Å queda por debajo de 0,035 Å.
    err = np.abs(m.z_star_A - z0)
    assert err.max() < 0.07 and err[z0 < 0.6].max() < 0.035
    assert np.abs(m.df_min_Hz + 8.0).max() < 0.8          # hasta ~6 % de la profundidad con paso de 0,2 Å


def test_zmin_flags_pixels_without_minimum_and_gives_uncertainty():
    z = np.linspace(0, 1, 11)
    df = np.empty((11, 8, 8))
    df[:, :, :4] = (-(1 - z))[:, None, None]             # monótona: el mínimo está en el extremo cercano
    df[:, :, 4:] = (20 * (z - 0.5) ** 2)[:, None, None]  # mínimo en 0,5
    m = zmin_map(df, z, noise_Hz=0.05, smooth_px=0.0, n_mc=30, seed=1)
    assert not m.valid[:, :4].any() and m.valid[:, 4:].all()
    assert np.isnan(m.z_star_A[:, :4]).all()
    assert np.allclose(m.z_star_A[:, 4:], 0.5, atol=1e-6)
    assert 0 < np.nanmedian(m.sigma_z_A) < 0.05


def test_noise_estimate_matches_injected_sigma():
    rng = np.random.default_rng(0)
    img = _blob() * 5 + rng.normal(0, 0.3, (64, 72))
    assert abs(noise_estimate(img, border_mask(img.shape, 0.1)) - 0.3) < 0.05


def test_noise_estimate_across_lines_is_unbiased_when_fast_axis_is_correlated():
    """Ruido correlacionado a lo largo de la línea (como el de la PLL): entre líneas se recupera σ; a lo largo, no."""
    rng = np.random.default_rng(1)
    white = rng.normal(0, 1, (200, 400))
    corr = ndi.gaussian_filter1d(white, 3.0, axis=1)
    corr *= 0.3 / corr.std()
    m = np.ones(corr.shape, bool)
    assert abs(noise_estimate(corr, m, axis=0) - 0.3) < 0.03
    assert noise_estimate(corr, m, axis=1) < 0.15


def test_zmin_vertex_exact_for_parabola_on_very_uneven_grid():
    """Parábola exacta con pasos muy desiguales: el vértice debe salir exacto (falla con la fórmula de paso uniforme)."""
    z = np.array([0.0, 0.05, 0.45, 0.5, 1.3, 1.35, 2.0])
    z0 = np.array([[0.31, 0.62], [0.9, 1.17]])
    df = 3.0 * (z[:, None, None] - z0[None]) ** 2 - 5.0
    m = zmin_map(df, z, smooth_px=0.0, n_mc=0)
    assert m.valid.all()
    assert np.abs(m.z_star_A - z0).max() < 1e-9 and np.abs(m.df_min_Hz + 5.0).max() < 1e-9


def _scan_table():
    import pandas as pd
    base = dict(molecula="X", ventana_completa=True, offset_x_A=1.0, offset_y_A=2.0, win_ancho_A=27.0, win_alto_A=27.0,
                scan_time_s=1000.0, win_x0_px=10, win_x1_px=209, win_y0_px=10, win_y1_px=209)
    rows = [dict(base, scan=100 + i, z_setpoint_A=10 + 0.2 * i) for i in range(6)]            # serie de referencia
    rows.append(dict(base, scan=150, z_setpoint_A=10.4, win_y1_px=160))                       # repetido tardío, ventana menor
    rows.append(dict(base, scan=106, z_setpoint_A=11.2, win_y1_px=170))                       # ventana más corta: entra (80 %)
    rows.append(dict(base, scan=107, z_setpoint_A=11.4, win_y1_px=100))                       # demasiado corta: fuera
    rows.append(dict(base, scan=108, z_setpoint_A=20.0))                                      # fondo por altura
    rows.append(dict(base, scan=109, z_setpoint_A=11.6, scan_time_s=200.0))                   # fondo por barrido rápido
    rows.append(dict(base, scan=110, z_setpoint_A=11.8, win_ancho_A=0.4, win_x1_px=12))       # ventana de 3 px
    return pd.DataFrame(rows)


def test_select_scans_rules_and_order_independence():
    from afmstruct.preprocess import select_scans
    t = _scan_table()
    use, bg, box = select_scans(t, "X")
    assert use.scan.tolist() == [100, 101, 102, 103, 104, 105, 106]       # el repetido 150 no sustituye al 102
    assert sorted(bg.scan) == [108, 109]
    assert box == {"win_x0_px": 10, "win_x1_px": 209, "win_y0_px": 10, "win_y1_px": 170}
    for seed in range(5):                                                   # no depende del orden de las filas
        u2, b2, box2 = select_scans(t.sample(frac=1, random_state=seed), "X")
        assert u2.scan.tolist() == use.scan.tolist() and box2 == box and sorted(b2.scan) == [108, 109]
    assert select_scans(t, "X", exclude=[102])[0].scan.tolist() == [100, 101, 150, 103, 104, 105, 106]


def test_ring_centres_on_synthetic_naphthalene():
    """Dos hexágonos fusionados dibujados como crestas gaussianas, más un halo oscuro abierto: 2 anillos, 1 par."""
    from afmstruct.graph import ring_adjacency, ring_centres
    dx, a = 0.137, 1.40
    c1, c2 = np.array([11.5, 11.0]), np.array([11.5, 11.0 + a * np.sqrt(3)])      # (y, x) en Å
    y, x = np.mgrid[:170, :180] * dx
    img = np.zeros(y.shape)
    for c in (c1, c2):
        v = [c + a * np.array([np.sin(t), np.cos(t)]) for t in np.pi / 6 + np.arange(6) * np.pi / 3]
        for p, q in zip(v, v[1:] + v[:1]):
            for s in np.linspace(0, 1, 12):
                m = p + s * (q - p)
                img = np.maximum(img, np.exp(-((y - m[0]) ** 2 + (x - m[1]) ** 2) / (2 * 0.28 ** 2)))
    halo = np.exp(-((y - 11.5) ** 2 + (x - 12.2) ** 2) / (2 * 2.6 ** 2))
    img = 6 * img - 4 * halo * (1 - img)                                    # borde atractivo oscuro
    rng = np.random.default_rng(0)
    df = np.stack([img * (1 - 0.1 * k) + rng.normal(0, 0.05, img.shape) for k in range(5)])
    p = dict(log_sigma_A=0.55, dist_min_A=1.6, radio_anillo_A=1.4, cierre_min=0.7, contraste_min_rel=0.25,
             persistencia_min=3, radio_agrupar_A=0.7, z_rel_max_A=1.4)
    rings = ring_centres(df, np.arange(5) * 0.2, dx, p)
    assert len(rings) == 2
    found = rings[["y_A", "x_A"]].to_numpy()
    assert all(np.min(np.hypot(*(found - c).T)) < 0.25 for c in (c1, c2))
    adj = ring_adjacency(rings)
    assert len(adj) == 1 and abs(adj.dist_A.iloc[0] - a * np.sqrt(3)) < 0.3
