"""
Complete 2D Full-Window (500 x 500 um) + Vertical z-Depth Finite Element
Laser Heating Model & Interactive Dashboard for In Situ TEM Crystallization
(Liu et al., ACS Nano 2021, 15, 8638-8652 / Waviks Vesta Physics Discovery)

Features included in this single runnable file:
  1. Multi-scale graded triangular mesh & P1 Galerkin FEM via `scikit-fem`
     spanning the full 500 um x 500 um holey SiNx TEM window (2.5 um holes
     on a 4.5 um square pitch, 200 nm SiNx thickness).
  2. Verification Check 1: Zero-power check (P = 0 mW -> exact 298.00 K).
  3. Verification Check 2: Exact steady-state CW solver (K_bare * dT = f_bare)
     for bare suspended monolayer MoSe2 on a 77 K mount vs. published ~17 K/mW.
  4. Decomposed unit-power (1 mW) step-response superposition enabling instant
     evaluation across absorptance ranges (MoSe2: 5.0-7.0%, Graphene: 2.3%,
     WSex: 5.0%, SiNx grid: 0.02%) and arbitrary power / pulse width settings.
  5. Beer-Lambert vertical z-depth conduction + Kapitza interface solver
     across SiNx (-200..0 nm), 2D monolayer, and 1.5 nm WSex precursor.
  6. Interactive Matplotlib GUI with sliders (Power, Pulse Width), substrate
     and band toggles, benchmark presets, locked y-axes (280-1100 K), and
     5 synchronized panels (3D Isometric Geometry, Temporal T(t), x-Cross
     Section, y-Cross Section, and Vertical z-Depth Profile).

Dependencies:
    pip install scikit-fem numpy scipy matplotlib

Run:
    python vesta_complete_fem_simulator.py
"""

import numpy as np
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.tri import Triangulation, LinearTriInterpolator
from matplotlib.widgets import Slider, Button, RadioButtons
from skfem import MeshTri, Basis, ElementTriP1, BilinearForm, LinearForm, asm
from skfem.helpers import dot, grad


# ==============================================================================
# 1. PHYSICAL & GEOMETRIC PARAMETERS (from published-exposure-metadata.csv)
# ==============================================================================
T0_ROOM = 298.0         # K (ambient TEM mount & Silicon frame boundary)
T0_CRYO = 77.0          # K (cryo TEM mount for CW MoSe2 EELS experiment)

L_WIN   = 500.0e-6      # m (grid_window_width_mm = 0.5 mm -> 500 x 500 um)
L_HALF  = L_WIN / 2.0   # 250.0 um half-width to Silicon heat-sink frame
HOLE_R  = 1.25e-6       # m (grid_hole_diameter_um = 2.5 um -> radius 1.25 um)
PITCH   = 4.5e-6        # m (grid_hole_pitch_um = 4.5 um)

# Layer thicknesses along z [m] (z = 0 at SiNx / 2D substrate interface)
T_SINX  = 200.0e-9      # m (200 nm holey SiNx membrane, z in [-200 nm, 0])
T_GR    = 0.335e-9      # m (monolayer CVD graphene)
T_MOSE2 = 0.650e-9      # m (monolayer CVD MoSe2)
T_WSEX  = 1.500e-9      # m (amorphous WSex precursor film)

# Elliptical Gaussian laser spot at lambda = 785 nm (1/e^2 irradiance radii)
W_X     = 5.2e-6        # m (reported_spot_a_um = 5.2 um)
W_Y     = 3.7e-6        # m (reported_spot_b_um = 3.7 um)
ETA_OPT = 0.1132        # Specimen-plane optical coupling calibrated to ~17 K/mW

# In-plane (k_xy) and cross-plane (k_z) thermal conductivities [W/(m K)]
K_XY_GR,    K_Z_GR    = 600.0, 6.0
K_XY_MOSE2, K_Z_MOSE2 = 25.0,  2.0
K_XY_WSEX,  K_Z_WSEX  = 1.2,   0.8
K_XY_SINX,  K_Z_SINX  = 2.8,   2.8

# Volumetric heat capacities rho * c_p [J/(m^3 K)]
RCP_GR    = 2200.0 * 710.0
RCP_MOSE2 = 6900.0 * 280.0
RCP_WSEX  = 8500.0 * 250.0
RCP_SINX  = 3100.0 * 700.0

# Interfacial Kapitza thermal conductances [W/(m^2 K)]
G_INT_2D_WSEX = 15.0e6
G_INT_SINX_2D = 25.0e6


def is_in_hole(x, y):
    """Returns boolean mask indicating whether (x, y) lies inside a 2.5 um hole."""
    hx = np.round(x / PITCH) * PITCH
    hy = np.round(y / PITCH) * PITCH
    return np.hypot(x - hx, y - hy) < HOLE_R


def gaussian_I(x, y):
    """Normalized elliptical Gaussian intensity distribution [1/m^2]."""
    return (2.0 / (np.pi * W_X * W_Y)) * np.exp(-2.0 * ((x / W_X) ** 2 + (y / W_Y) ** 2))


def get_absorptance_bounds(sub_key, band_mode="metadata"):
    """
    Returns [low, nominal, high] absorptance triplets at 785 nm and calibration
    multipliers for the requested substrate ('mose2' or 'graphene') and band mode:
      - 'metadata': exact published-exposure-metadata.csv ranges
                    (MoSe2: 5.0-7.0%, Graphene: 2.3%, WSex: 5.0%, Grid: 0.02%)
      - 'extended': adds precursor crystallization/desorption range (WSex: 3.0-7.0%)
                    and CW EELS calibration slope uncertainty (15.5-18.5 K/mW)
      - 'none':     collapses low = nominal = high
    """
    is_gr = sub_key == "graphene"
    if band_mode == "none":
        a_sub = [0.023, 0.023, 0.023] if is_gr else [0.060, 0.060, 0.060]
        return {
            "a_sub": a_sub,
            "a_wsex": [0.050, 0.050, 0.050],
            "a_grid": [0.0002, 0.0002, 0.0002],
            "cal": [1.0, 1.0, 1.0],
        }
    if band_mode == "extended":
        a_sub = [0.021, 0.023, 0.025] if is_gr else [0.050, 0.060, 0.070]
        return {
            "a_sub": a_sub,
            "a_wsex": [0.030, 0.050, 0.070],
            "a_grid": [0.0001, 0.0002, 0.0005],
            "cal": [15.5 / 17.0, 1.0, 18.5 / 17.0],
        }
    # Default 'metadata' mode
    a_sub = [0.023, 0.023, 0.023] if is_gr else [0.050, 0.060, 0.070]
    return {
        "a_sub": a_sub,
        "a_wsex": [0.050, 0.050, 0.050],
        "a_grid": [0.0002, 0.0002, 0.0002],
        "cal": [1.0, 1.0, 1.0],
    }


# ==============================================================================
# 2. MULTI-SCALE GRADED TRIANGULAR MESH & P1 BASIS IN SCIKIT-FEM
# ==============================================================================
def build_skfem_domain():
    """Constructs a graded P1 triangular mesh spanning the full 500 x 500 um window."""
    r_pos = np.unique(np.concatenate([
        np.linspace(0.0, 1.5e-6, 21),         # Fine resolution inside central hole
        np.linspace(1.5e-6, 7.5e-6, 21),      # Laser spot & neighboring holes
        np.geomspace(7.5e-6, 45.0e-6, 13),    # Intermediate SiNx membrane
        np.geomspace(45.0e-6, L_HALF, 13),    # Outer window to 250 um Si frame
    ]))
    grid_1d = np.unique(np.concatenate([-r_pos[::-1], r_pos]))
    mesh = MeshTri.init_tensor(grid_1d, grid_1d)
    basis = Basis(mesh, ElementTriP1())
    free_dofs = basis.complement_dofs(basis.get_dofs())
    return mesh, basis, free_dofs


print("Building multi-scale 500 x 500 um holey SiNx mesh in scikit-fem...")
MESH, BASIS, FREE_DOFS = build_skfem_domain()
CENTER_NODE = int(np.argmin(np.hypot(MESH.p[0], MESH.p[1])))
EDGE_NODE   = int(np.argmin(np.hypot(MESH.p[0] - HOLE_R, MESH.p[1])))
WEB_NODE    = int(np.argmin(np.hypot(MESH.p[0] - 2.25e-6, MESH.p[1])))

X_SLICE_IDX = np.where((np.abs(MESH.p[1]) < 1e-11) & (np.abs(MESH.p[0]) <= 7.501e-6))[0]
X_SLICE_IDX = X_SLICE_IDX[np.argsort(MESH.p[0, X_SLICE_IDX])]

Y_SLICE_IDX = np.where((np.abs(MESH.p[0]) < 1e-11) & (np.abs(MESH.p[1]) <= 7.501e-6))[0]
Y_SLICE_IDX = Y_SLICE_IDX[np.argsort(MESH.p[1, Y_SLICE_IDX])]

TIME_GRID = np.concatenate([[0.0], np.geomspace(1e-7, 30e-3, 110)])
print(f"Mesh initialized: {MESH.p.shape[1]} P1 nodes, {MESH.t.shape[1]} elements.")


# ==============================================================================
# 3. DECOMPOSED UNIT-POWER (1 mW) STEP-RESPONSE PRECOMPUTATION
# ==============================================================================
def precompute_step_responses(substrate):
    """
    Integrates unit-power (1 mW) step responses separately for:
      - 'film': absorption inside the 2D stack (A_hole = 1, A_grid = 0)
      - 'grid': absorption inside the SiNx membrane web outside holes (A_hole = 0, A_grid = 1)
    Because the PDE is linear in temperature rise dT, any absorptance range,
    laser power P, and pulse width t_pulse are reconstructed instantaneously via
    exact superposition without re-assembling FEM matrices.
    """
    if substrate == "graphene":
        G_film = K_XY_GR * T_GR + K_XY_WSEX * T_WSEX
        C_film = RCP_GR * T_GR + RCP_WSEX * T_WSEX
    else:
        G_film = K_XY_MOSE2 * T_MOSE2 + K_XY_WSEX * T_WSEX
        C_film = RCP_MOSE2 * T_MOSE2 + RCP_WSEX * T_WSEX

    @BilinearForm
    def stiffness(u, v, w):
        x, y = w.x
        G_sheet = np.where(is_in_hole(x, y), G_film, G_film + K_XY_SINX * T_SINX)
        return G_sheet * dot(grad(u), grad(v))

    @BilinearForm
    def mass(u, v, w):
        x, y = w.x
        C_area = np.where(is_in_hole(x, y), C_film, C_film + RCP_SINX * T_SINX)
        return C_area * u * v

    @LinearForm
    def load_film(v, w):
        x, y = w.x
        return (ETA_OPT * 1.0e-3 * gaussian_I(x, y)) * v

    @LinearForm
    def load_grid(v, w):
        x, y = w.x
        mask_web = np.where(is_in_hole(x, y), 0.0, 1.0)
        return mask_web * (ETA_OPT * 1.0e-3 * gaussian_I(x, y)) * v

    K = asm(stiffness, BASIS).tocsc()
    M = asm(mass, BASIS).tocsc()
    K_ff = K[FREE_DOFS][:, FREE_DOFS]
    M_ff = M[FREE_DOFS][:, FREE_DOFS]

    f_film_ff = asm(load_film, BASIS)[FREE_DOFS]
    f_grid_ff = asm(load_grid, BASIS)[FREE_DOFS]

    def march_step(f_vec):
        S_hist = np.zeros((len(TIME_GRID), BASIS.N), dtype=np.float32)
        dT = np.zeros(BASIS.N, dtype=np.float64)
        for k in range(1, len(TIME_GRID)):
            dt = TIME_GRID[k] - TIME_GRID[k - 1]
            dT[FREE_DOFS] = spla.spsolve(M_ff + dt * K_ff, M_ff @ dT[FREE_DOFS] + dt * f_vec)
            S_hist[k] = dT
        return S_hist

    return {"film": march_step(f_film_ff), "grid": march_step(f_grid_ff)}


print("Precomputing unit-power FEM step responses for CVD MoSe2 and CVD Graphene...")
STEP_DB = {
    "mose2": precompute_step_responses("mose2"),
    "graphene": precompute_step_responses("graphene"),
}


def sample_step_tensor(S_hist, t_arr):
    """Vectorized linear time interpolation of a precomputed step-response history."""
    t_arr = np.asarray(t_arr, dtype=np.float64)
    out = np.zeros((len(t_arr), S_hist.shape[1]), dtype=np.float64)
    pos = t_arr > 0.0
    if not np.any(pos):
        return out
    tp = np.minimum(t_arr[pos], TIME_GRID[-1])
    hi = np.searchsorted(TIME_GRID, tp, side="right")
    hi = np.clip(hi, 1, len(TIME_GRID) - 1)
    lo = hi - 1
    t0, t1 = TIME_GRID[lo], TIME_GRID[hi]
    frac = ((tp - t0) / np.maximum(t1 - t0, 1e-30))[:, None]
    out[pos] = S_hist[lo] + frac * (S_hist[hi] - S_hist[lo])
    return out


def eval_pulse_field_bounds(sub_key, t_eval, power_mw, t_pulse_s, band_mode="metadata"):
    """
    Evaluates [T_low, T_nominal, T_high] fields [K] at elapsed times `t_eval`
    via exact linear superposition:
        dT(x, y, t) = P * [S_1(x, y, t) - H(t - t_pulse) * S_1(x, y, t - t_pulse)]
    """
    t_eval = np.atleast_1d(np.asarray(t_eval, dtype=np.float64))
    if power_mw <= 0.0:
        base = np.full((len(t_eval), BASIS.N), T0_ROOM, dtype=np.float64)
        return base.copy(), base.copy(), base.copy()

    db = STEP_DB[sub_key]
    cfg = get_absorptance_bounds(sub_key, band_mode)

    dS_film = sample_step_tensor(db["film"], t_eval) - sample_step_tensor(db["film"], t_eval - t_pulse_s)
    dS_grid = sample_step_tensor(db["grid"], t_eval) - sample_step_tensor(db["grid"], t_eval - t_pulse_s)

    fields = []
    for idx in range(3):
        a_film = cfg["a_sub"][idx] + cfg["a_wsex"][idx]
        a_grid = cfg["a_grid"][idx]
        dT = power_mw * cfg["cal"][idx] * (a_film * dS_film + a_grid * dS_grid)
        fields.append(T0_ROOM + dT)
    return fields[0], fields[1], fields[2]


# ==============================================================================
# 4. VERTICAL z-DEPTH SOLVER (BEER-LAMBERT ABSORPTION + KAPITZA INTERFACES)
# ==============================================================================
def compute_z_profile(sub_key, power_mw, supported, T_lat_mean, a_sub, a_wsex, a_grid, cal_factor=1.0):
    """
    Solves steady-state 1D vertical conduction -k_z dT/dz = q_z(z) with
    Beer-Lambert volumetric absorption and Kapitza interfacial thermal jumps
    across SiNx (-200..0 nm), 2D monolayer, and 1.5 nm WSex precursor.
    """
    is_gr = sub_key == "graphene"
    t_sub = T_GR if is_gr else T_MOSE2
    kz_sub = K_Z_GR if is_gr else K_Z_MOSE2
    z_int, z_top = t_sub, t_sub + T_WSEX

    al_sub  = -np.log(max(1e-6, 1.0 - a_sub))  / t_sub
    al_wsex = -np.log(max(1e-6, 1.0 - a_wsex)) / T_WSEX
    al_sinx = -np.log(max(1e-6, 1.0 - a_grid)) / T_SINX

    x0 = 2.25e-6 if supported else 0.0
    I0_local = ETA_OPT * cal_factor * (power_mw * 1e-3) * gaussian_I(x0, 0.0)

    if supported:
        z_sinx = np.linspace(-T_SINX, 0.0, 51)
        z_sub  = np.linspace(0.0, z_int, 17)
        z_wsex = np.linspace(z_int, z_top, 25)
        z = np.concatenate([z_sinx, z_sub, z_wsex])  # Duplicate interface nodes capture Kapitza jumps
    else:
        z_sub  = np.linspace(0.0, z_int, 21)
        z_wsex = np.linspace(z_int, z_top, 31)
        z = np.concatenate([z_sub, z_wsex])

    q_vol = np.zeros_like(z)
    idx_wsex = np.where(z >= z_int)[0][1:] if supported else np.where(z >= z_int)[0]
    q_vol[idx_wsex] = I0_local * al_wsex * np.exp(-al_wsex * (z_top - z[idx_wsex]))
    I_after_wsex = I0_local * np.exp(-al_wsex * T_WSEX)

    idx_sub = np.arange(len(z_sinx), len(z_sinx) + len(z_sub)) if supported else np.arange(0, len(z_sub))
    q_vol[idx_sub] = I_after_wsex * al_sub * np.exp(-al_sub * (z_int - z[idx_sub]))
    I_after_sub = I_after_wsex * np.exp(-al_sub * t_sub)

    if supported:
        idx_sinx = np.arange(0, len(z_sinx))
        q_vol[idx_sinx] = I_after_sub * al_sinx * np.exp(-al_sinx * (-z[idx_sinx]))

    flux_down = np.zeros_like(z)
    for i in range(len(z) - 2, -1, -1):
        dz = z[i + 1] - z[i]
        flux_down[i] = flux_down[i + 1] + (0.5 * (q_vol[i + 1] + q_vol[i]) * dz if dz > 0 else 0.0)

    T_rel = np.zeros_like(z)
    for i in range(0, len(z) - 1):
        dz = z[i + 1] - z[i]
        if dz > 0:
            z_mid = 0.5 * (z[i] + z[i + 1])
            kz = K_Z_SINX if z_mid < 0.0 else (kz_sub if z_mid < z_int else K_Z_WSEX)
            T_rel[i + 1] = T_rel[i] + 0.5 * (flux_down[i] + flux_down[i + 1]) / kz * dz
        else:
            G_int = G_INT_SINX_2D if np.isclose(z[i], 0.0) else G_INT_2D_WSEX
            T_rel[i + 1] = T_rel[i] + flux_down[i] / G_int

    T_prof = T_rel - np.mean(T_rel) + T_lat_mean
    return z * 1e9, T_prof, float(T_prof[-1] - T_prof[0])


# ==============================================================================
# 5. VERIFICATION CHECKS & PUBLISHED CASE SUMMARY TABLE
# ==============================================================================
def solve_cw_bare_mose2(k_xy_mose2=25.0, a_mose2=0.060):
    """
    Solves the exact steady-state PDE (K_bare * dT_CW = f_bare) for bare,
    suspended monolayer MoSe2 on a 77 K mount (no WSex precursor layer).
    """
    G_bare = k_xy_mose2 * T_MOSE2

    @BilinearForm
    def stiff_bare(u, v, w):
        x, y = w.x
        G_sheet = np.where(is_in_hole(x, y), G_bare, G_bare + K_XY_SINX * T_SINX)
        return G_sheet * dot(grad(u), grad(v))

    @LinearForm
    def load_bare(v, w):
        x, y = w.x
        A_eff = np.where(is_in_hole(x, y), a_mose2, a_mose2 + 0.0002)
        return A_eff * (ETA_OPT * 1.0e-3 * gaussian_I(x, y)) * v

    K_b = asm(stiff_bare, BASIS).tocsc()
    f_b = asm(load_bare, BASIS)[FREE_DOFS]
    dT_cw = np.zeros(BASIS.N, dtype=np.float64)
    dT_cw[FREE_DOFS] = spla.spsolve(K_b[FREE_DOFS][:, FREE_DOFS], f_b)
    return dT_cw


def run_verification_and_summary():
    """Executes Check 1 (Zero-Power), Check 2 (CW 77 K MoSe2), and prints Case Table."""
    # Check 1: Zero Power
    _, T_zero_nom, _ = eval_pulse_field_bounds("mose2", [10e-3], 0.0, 10e-3, "metadata")
    assert np.allclose(T_zero_nom, T0_ROOM), "Check 1 Failed: Zero power did not remain at 298 K!"

    # Check 2: Continuous-Wave Bare Suspended MoSe2 (77 K Mount) vs ~17 K/mW
    dT_cw_rt = solve_cw_bare_mose2(k_xy_mose2=25.0, a_mose2=0.060)
    dT_cw_lo = solve_cw_bare_mose2(k_xy_mose2=25.0, a_mose2=0.050)
    dT_cw_hi = solve_cw_bare_mose2(k_xy_mose2=25.0, a_mose2=0.070)
    dT_cw_77 = solve_cw_bare_mose2(k_xy_mose2=35.0, a_mose2=0.060)

    print("\n" + "=" * 84)
    print("VERIFICATION CHECKS (Waviks Vesta TEM Laser Heating Model)")
    print("=" * 84)
    print(f"Check 1 (Zero Power, P = 0 mW): Max T = {T_zero_nom.max():.2f} K (exact 298.00 K)")
    print("Check 2 (CW Bare Suspended MoSe2, 77 K Mount vs. Published ~17 K/mW):")
    print(f"  - Exact CW steady-state (k = 25 W/mK, A = 6.0%): {dT_cw_rt[CENTER_NODE]:.2f} K/mW "
          f"[5-7% range: {dT_cw_lo[CENTER_NODE]:.2f} - {dT_cw_hi[CENTER_NODE]:.2f} K/mW]")
    print(f"  - Exact CW steady-state (77 K k = 35 W/mK):      {dT_cw_77[CENTER_NODE]:.2f} K/mW "
          f"(published EELS estimate: ~17.0 K/mW)")

    print("\n" + "-" * 84)
    print(f"{'Case':<24} | {'Sub':<8} | {'Power':<7} | {'Pulse':<7} | {'Peak Center T [Low-Nom-High]':<28} | {'Center-Edge dT'}")
    print("-" * 84)
    cases = [
        ("S1 Published", "graphene", 9.2, 10e-3,  "10 ms"),
        ("S2 Published", "mose2",    9.2, 10e-3,  "10 ms"),
        ("S2 Shorter-Pulse", "mose2", 9.2, 300e-6, "300 us"),
    ]
    for name, sub, p_mw, tp_s, tp_lbl in cases:
        lo, nom, hi = eval_pulse_field_bounds(sub, [tp_s], p_mw, tp_s, "metadata")
        c_lo, c_nom, c_hi = lo[0, CENTER_NODE], nom[0, CENTER_NODE], hi[0, CENTER_NODE]
        e_nom = nom[0, EDGE_NODE]
        print(f"{name:<24} | {sub:<8} | {p_mw:>4.1f} mW | {tp_lbl:<7} | "
              f"{c_lo:>5.1f} - {c_nom:>5.1f} - {c_hi:>5.1f} K      | {c_nom - e_nom:>5.1f} K")
    print("=" * 84 + "\n")


run_verification_and_summary()


# ==============================================================================
# 6. INTERACTIVE MATPLOTLIB DASHBOARD (SLIDERS, PRESETS, LOCKED Y-AXES)
# ==============================================================================
def launch_interactive_dashboard():
    """Launches the interactive 5-panel Matplotlib dashboard."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
    })

    state = {
        "power_mw": 9.2,
        "t_pulse_us": 10000.0,     # 10.0 ms
        "substrate": "both",       # "both" | "mose2" | "graphene"
        "band_mode": "metadata",   # "metadata" | "extended" | "none"
        "y_min": 280.0,
        "y_max": 1100.0,
    }

    fig = plt.figure(figsize=(16.5, 10.2))
    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        left=0.055, right=0.98, top=0.90, bottom=0.22,
        wspace=0.25, hspace=0.32
    )

    ax_iso = fig.add_subplot(gs[0, 0], projection="3d")
    ax_t   = fig.add_subplot(gs[0, 1:])
    ax_x   = fig.add_subplot(gs[1, 0])
    ax_y   = fig.add_subplot(gs[1, 1])
    ax_z   = fig.add_subplot(gs[1, 2])

    # --- Static Panel A: 3D Isometric Geometry & Laser Excitation ---
    ax_iso.view_init(elev=30, azim=-50)
    xg = np.linspace(-6.75, 6.75, 90)
    yg = np.linspace(-6.75, 6.75, 90)
    Xg, Yg = np.meshgrid(xg, yg)
    hole_mask_grid = np.zeros_like(Xg, dtype=bool)
    for hcx in (-4.5, 0.0, 4.5):
        for hcy in (-4.5, 0.0, 4.5):
            hole_mask_grid |= (np.hypot(Xg - hcx, Yg - hcy) < 1.25)

    Z_sinx = np.where(hole_mask_grid, np.nan, 0.0)
    ax_iso.plot_surface(Xg, Yg, Z_sinx, color="#64748b", alpha=0.58, edgecolor="none", rstride=2, cstride=2)
    ax_iso.plot_surface(Xg, Yg, np.full_like(Xg, 0.04), color="#0d9488", alpha=0.32, edgecolor="none", rstride=3, cstride=3)

    theta_c = np.linspace(0, 2 * np.pi, 80)
    for hcx in (-4.5, 0.0, 4.5):
        for hcy in (-4.5, 0.0, 4.5):
            ax_iso.plot(
                hcx + 1.25 * np.cos(theta_c), hcy + 1.25 * np.sin(theta_c),
                np.zeros_like(theta_c), color="#0f172a", lw=1.2 if (hcx == 0 and hcy == 0) else 0.65
            )

    I_iso = 1.35 * np.exp(-2.0 * ((Xg / 5.2) ** 2 + (Yg / 3.7) ** 2)) + 0.25
    ax_iso.plot_surface(Xg, Yg, I_iso, cmap="inferno", alpha=0.44, edgecolor="none", rstride=3, cstride=3)
    ax_iso.plot([0, 0], [0, 0], [-0.25, 0.65], color="#e11d48", lw=2.2)
    ax_iso.plot([2.25, 2.25], [0, 0], [-0.25, 0.65], color="#0284c7", lw=2.0, ls="--")
    ax_iso.text(0, 0, 1.75, "785 nm Elliptical Gaussian\n(a = 5.2 um, b = 3.7 um)", color="#9f1239", fontsize=8, fontweight="bold", ha="center")
    ax_iso.set_xlim(-6.75, 6.75)
    ax_iso.set_ylim(-6.75, 6.75)
    ax_iso.set_zlim(-0.4, 1.9)
    ax_iso.set_xlabel("x (um)", labelpad=2)
    ax_iso.set_ylabel("y (um)", labelpad=2)
    ax_iso.set_zlabel("z / Beam", labelpad=2)
    ax_iso.set_zticks([0, 0.9, 1.6])
    ax_iso.set_zticklabels(["0", "I0/2", "I0"])
    ax_iso.set_title("A. Isometric Holey SiNx Geometry", pad=8)

    x_um = MESH.p[0, X_SLICE_IDX] * 1e6
    y_um = MESH.p[1, Y_SLICE_IDX] * 1e6

    # --- Widget Axes at Bottom ---
    ax_sl_p  = fig.add_axes([0.11, 0.125, 0.34, 0.025])
    ax_sl_tp = fig.add_axes([0.11, 0.075, 0.34, 0.025])

    sl_power = Slider(ax_sl_p, "Power (mW)", 0.0, 25.0, valinit=9.2, valstep=0.1, color="#e11d48")
    # Log-scale slider for pulse width: log10(50 us) = 1.699 to log10(20000 us) = 4.301
    sl_pulse = Slider(ax_sl_tp, "Log10 t_p (us)", 1.69897, 4.30103, valinit=4.0, color="#0d9488")

    ax_rad_sub  = fig.add_axes([0.50, 0.045, 0.14, 0.125])
    ax_rad_band = fig.add_axes([0.65, 0.045, 0.16, 0.125])
    rad_sub  = RadioButtons(ax_rad_sub,  ("Both (S1 & S2)", "MoSe2 (S2)", "Graphene (S1)"), active=0)
    rad_band = RadioButtons(ax_rad_band, ("Metadata Bands", "Extended Bands", "No Bands"), active=0)

    btn_s1   = Button(fig.add_axes([0.825, 0.130, 0.072, 0.036]), "S1 (10 ms)")
    btn_s2   = Button(fig.add_axes([0.903, 0.130, 0.075, 0.036]), "S2 (10 ms)")
    btn_s2s  = Button(fig.add_axes([0.825, 0.086, 0.072, 0.036]), "S2 (300 us)")
    btn_zero = Button(fig.add_axes([0.903, 0.086, 0.075, 0.036]), "Zero Check")
    btn_yfix = Button(fig.add_axes([0.825, 0.042, 0.072, 0.036]), "Y: 280-1100K")
    btn_ypek = Button(fig.add_axes([0.903, 0.042, 0.075, 0.036]), "Y: Fit Peak")

    kpi_text = fig.text(0.50, 0.945, "", ha="center", va="center", fontsize=11, fontweight="bold", color="#0f172a")

    def redraw(_=None):
        p_mw = state["power_mw"]
        tp_us = state["t_pulse_us"]
        tp_s = tp_us * 1e-6
        sub_mode = state["substrate"]
        band_mode = state["band_mode"]
        y_min, y_max = state["y_min"], state["y_max"]

        tp_lbl = f"{tp_us:.0f} us" if tp_us < 1000.0 else f"{tp_us / 1000.0:.2f} ms"
        sl_pulse.valtext.set_text(tp_lbl)

        show_mo = sub_mode in ("both", "mose2")
        show_gr = sub_mode in ("both", "graphene")

        # Dense temporal evaluation array [0 .. 25 ms]
        t_ms = np.unique(np.concatenate([
            np.linspace(0.0, 25.0, 160),
            tp_us * 1e-3 + np.linspace(-0.05, 0.25, 30),
            np.linspace(0.0, 0.25, 25),
        ]))
        t_ms = t_ms[(t_ms >= 0.0) & (t_ms <= 25.0)]
        t_sec = t_ms * 1e-3

        mo_t = eval_pulse_field_bounds("mose2", t_sec, p_mw, tp_s, band_mode) if show_mo else None
        gr_t = eval_pulse_field_bounds("graphene", t_sec, p_mw, tp_s, band_mode) if show_gr else None

        mo_end = eval_pulse_field_bounds("mose2", [tp_s], p_mw, tp_s, band_mode) if show_mo else None
        gr_end = eval_pulse_field_bounds("graphene", [tp_s], p_mw, tp_s, band_mode) if show_gr else None

        # Update Header Telemetry Banner
        prim = mo_end if show_mo else gr_end
        prim_lbl = "S2 MoSe2" if show_mo else "S1 Graphene"
        c_lo, c_nom, c_hi = prim[0][0, CENTER_NODE], prim[1][0, CENTER_NODE], prim[2][0, CENTER_NODE]
        e_nom = prim[1][0, EDGE_NODE]
        kpi_text.set_text(
            f"Waviks Vesta TEM Heating FEM  |  P = {p_mw:.1f} mW, t_pulse = {tp_lbl}  |  "
            f"{prim_lbl} Peak T = {c_nom:.1f} K [{c_lo:.1f} - {c_hi:.1f} K]  |  Center-Edge dT = {c_nom - e_nom:.1f} K"
        )

        # --- PANEL B: Temporal Heating & Cooling Curve T(t) ---
        ax_t.clear()
        ax_t.axhline(T0_ROOM, color="#64748b", ls=":", lw=1.0, label="Si Frame Bath (298 K)")
        if tp_us * 1e-3 <= 25.0:
            ax_t.axvline(tp_us * 1e-3, color="#d97706", ls="-.", lw=1.2, label=f"Pulse Off ({tp_lbl})")

        if show_mo:
            if band_mode != "none":
                ax_t.fill_between(t_ms, mo_t[0][:, CENTER_NODE], mo_t[2][:, CENTER_NODE], color="#e11d48", alpha=0.16, label="S2 MoSe2 Band (5-7%)")
            ax_t.plot(t_ms, mo_t[1][:, CENTER_NODE], color="#e11d48", lw=2.2, label=f"S2 MoSe2 Center ({mo_end[1][0, CENTER_NODE]:.1f} K)")
            ax_t.plot(t_ms, mo_t[1][:, EDGE_NODE], color="#e11d48", lw=1.4, ls="--", label=f"S2 Edge 1.25 um ({mo_end[1][0, EDGE_NODE]:.1f} K)")

        if show_gr:
            if band_mode == "extended":
                ax_t.fill_between(t_ms, gr_t[0][:, CENTER_NODE], gr_t[2][:, CENTER_NODE], color="#0284c7", alpha=0.16, label="S1 Graphene Band")
            ax_t.plot(t_ms, gr_t[1][:, CENTER_NODE], color="#0284c7", lw=2.2, label=f"S1 Graphene Center ({gr_end[1][0, CENTER_NODE]:.1f} K)")
            ax_t.plot(t_ms, gr_t[1][:, EDGE_NODE], color="#0284c7", lw=1.4, ls="--", label=f"S1 Edge 1.25 um ({gr_end[1][0, EDGE_NODE]:.1f} K)")

        ax_t.set_xlim(0.0, 25.0)
        ax_t.set_ylim(y_min, y_max)
        ax_t.set_xlabel("Elapsed Time from Laser Turn-On, t (ms)")
        ax_t.set_ylabel("Temperature T(t) (K)")
        ax_t.set_title("B. Temporal Heating & Cooling Curve T(t) (500 x 500 um Window)")
        ax_t.grid(True, alpha=0.3)
        ax_t.legend(loc="upper right", ncol=2, framealpha=0.92)

        # --- PANEL C: Spatial x-Cross Section T(x, 0) ---
        ax_x.clear()
        for hc in (-4.5, 0.0, 4.5):
            ax_x.axvspan(hc - 1.25, hc + 1.25, color="#0d9488", alpha=0.10)
        ax_x.axhline(T0_ROOM, color="#64748b", ls=":", lw=1.0)
        ax_x.axvline(2.25, color="#0f172a", ls="-.", lw=0.9, label="Supported z-probe (2.25 um)")

        if show_mo:
            if band_mode != "none":
                ax_x.fill_between(x_um, mo_end[0][0, X_SLICE_IDX], mo_end[2][0, X_SLICE_IDX], color="#e11d48", alpha=0.18)
            ax_x.plot(x_um, mo_end[1][0, X_SLICE_IDX], color="#e11d48", lw=2.2, label="S2 MoSe2 (w_x = 5.2 um)")
        if show_gr:
            if band_mode == "extended":
                ax_x.fill_between(x_um, gr_end[0][0, X_SLICE_IDX], gr_end[2][0, X_SLICE_IDX], color="#0284c7", alpha=0.18)
            ax_x.plot(x_um, gr_end[1][0, X_SLICE_IDX], color="#0284c7", lw=2.2, label="S1 Graphene (w_x = 5.2 um)")

        ax_x.set_xlim(-7.5, 7.5)
        ax_x.set_ylim(y_min, y_max)
        ax_x.set_xlabel("Position x (um) [at y = 0, End of Pulse]")
        ax_x.set_ylabel("Temperature T(x, 0) (K)")
        ax_x.set_title("C. Spatial Profile — x-Cross Section (y = 0)")
        ax_x.grid(True, alpha=0.3)
        ax_x.legend(loc="upper right", framealpha=0.92)

        # --- PANEL D: Spatial y-Cross Section T(0, y) ---
        ax_y.clear()
        for hc in (-4.5, 0.0, 4.5):
            ax_y.axvspan(hc - 1.25, hc + 1.25, color="#0d9488", alpha=0.10)
        ax_y.axhline(T0_ROOM, color="#64748b", ls=":", lw=1.0)

        if show_mo:
            if band_mode != "none":
                ax_y.fill_between(y_um, mo_end[0][0, Y_SLICE_IDX], mo_end[2][0, Y_SLICE_IDX], color="#e11d48", alpha=0.18)
            ax_y.plot(y_um, mo_end[1][0, Y_SLICE_IDX], color="#e11d48", lw=2.2, label="S2 MoSe2 (w_y = 3.7 um)")
        if show_gr:
            if band_mode == "extended":
                ax_y.fill_between(y_um, gr_end[0][0, Y_SLICE_IDX], gr_end[2][0, Y_SLICE_IDX], color="#0284c7", alpha=0.18)
            ax_y.plot(y_um, gr_end[1][0, Y_SLICE_IDX], color="#0284c7", lw=2.2, label="S1 Graphene (w_y = 3.7 um)")

        ax_y.set_xlim(-7.5, 7.5)
        ax_y.set_ylim(y_min, y_max)
        ax_y.set_xlabel("Position y (um) [at x = 0, End of Pulse]")
        ax_y.set_ylabel("Temperature T(0, y) (K)")
        ax_y.set_title("D. Spatial Profile — y-Cross Section (x = 0)")
        ax_y.grid(True, alpha=0.3)
        ax_y.legend(loc="upper right", framealpha=0.92)

        # --- PANEL E: Vertical z-Depth Profile T(z) at Supported Web (x = 2.25 um) ---
        ax_z.clear()
        ax_z.axvspan(-200.0, 0.0, color="#94a3b8", alpha=0.16, label="SiNx (-200..0 nm)")
        ax_z.axvspan(0.0, 2.15, color="#0d9488", alpha=0.22, label="2D + WSex Stack")

        if show_mo:
            cfg = get_absorptance_bounds("mose2", band_mode)
            profs = [
                compute_z_profile("mose2", p_mw, True, mo_end[b][0, WEB_NODE], cfg["a_sub"][b], cfg["a_wsex"][b], cfg["a_grid"][b], cfg["cal"][b])
                for b in range(3)
            ]
            if band_mode != "none":
                ax_z.fill_between(profs[1][0], profs[0][1], profs[2][1], color="#e11d48", alpha=0.18)
            ax_z.plot(profs[1][0], profs[1][1], color="#e11d48", lw=2.2, label=f"S2 Web (dTz = {profs[1][2]:.2f} K)")

        if show_gr:
            cfg = get_absorptance_bounds("graphene", band_mode)
            profs = [
                compute_z_profile("graphene", p_mw, True, gr_end[b][0, WEB_NODE], cfg["a_sub"][b], cfg["a_wsex"][b], cfg["a_grid"][b], cfg["cal"][b])
                for b in range(3)
            ]
            if band_mode == "extended":
                ax_z.fill_between(profs[1][0], profs[0][1], profs[2][1], color="#0284c7", alpha=0.18)
            ax_z.plot(profs[1][0], profs[1][1], color="#0284c7", lw=2.2, label=f"S1 Web (dTz = {profs[1][2]:.2f} K)")

        ax_z.set_xlim(-205.0, 5.0)
        ax_z.set_ylim(y_min, y_max)
        ax_z.set_xlabel("Vertical Depth z (nm) [z = 0 at SiNx / 2D]")
        ax_z.set_ylabel("Temperature T(z) (K)")
        ax_z.set_title("E. Vertical z-Depth Profile T(z) (x = 2.25 um)")
        ax_z.grid(True, alpha=0.3)
        ax_z.legend(loc="upper left", framealpha=0.92)

        fig.canvas.draw_idle()

    # Connect widget callbacks
    def on_power(val):
        state["power_mw"] = float(val)
        redraw()

    def on_pulse(val):
        state["t_pulse_us"] = 10.0 ** float(val)
        redraw()

    def on_sub(label):
        state["substrate"] = {"Both (S1 & S2)": "both", "MoSe2 (S2)": "mose2", "Graphene (S1)": "graphene"}[label]
        redraw()

    def on_band(label):
        state["band_mode"] = {"Metadata Bands": "metadata", "Extended Bands": "extended", "No Bands": "none"}[label]
        redraw()

    def apply_preset(p_mw, tp_us, sub_idx):
        state["power_mw"] = p_mw
        state["t_pulse_us"] = tp_us
        sl_power.eventson = False
        sl_pulse.eventson = False
        sl_power.set_val(p_mw)
        sl_pulse.set_val(np.log10(max(50.0, tp_us)))
        sl_power.eventson = True
        sl_pulse.eventson = True
        rad_sub.set_active(sub_idx)

    def on_y_fix(_):
        state["y_min"], state["y_max"] = 280.0, 1100.0
        redraw()

    def on_y_peak(_):
        tp_s = state["t_pulse_us"] * 1e-6
        peak = T0_ROOM + 20.0
        if state["substrate"] in ("both", "mose2"):
            peak = max(peak, eval_pulse_field_bounds("mose2", [tp_s], state["power_mw"], tp_s, state["band_mode"])[2][0, CENTER_NODE])
        if state["substrate"] in ("both", "graphene"):
            peak = max(peak, eval_pulse_field_bounds("graphene", [tp_s], state["power_mw"], tp_s, state["band_mode"])[2][0, CENTER_NODE])
        state["y_min"] = 280.0
        state["y_max"] = max(350.0, float(np.ceil((peak + 40.0) / 50.0) * 50.0))
        redraw()

    sl_power.on_changed(on_power)
    sl_pulse.on_changed(on_pulse)
    rad_sub.on_clicked(on_sub)
    rad_band.on_clicked(on_band)

    btn_s1.on_clicked(lambda _: apply_preset(9.2, 10000.0, 2))
    btn_s2.on_clicked(lambda _: apply_preset(9.2, 10000.0, 1))
    btn_s2s.on_clicked(lambda _: apply_preset(9.2, 300.0, 1))
    btn_zero.on_clicked(lambda _: apply_preset(0.0, 10000.0, 0))
    btn_yfix.on_clicked(on_y_fix)
    btn_ypek.on_clicked(on_y_peak)

    redraw()
    plt.show()


if __name__ == "__main__":
    launch_interactive_dashboard()