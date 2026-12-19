"""Task 2.10 baseline: Thermal Drift Digital Twin in AFM (3-node thermal RC network).
Links a prescribed stage heating programme (heat -> hold -> cool) to:
  - 3 internal thermal states (T_stage, T_holder, T_scanner) via RC ODE
  - 4 virtual holder temperature sensors with realistic Gaussian noise
  - X, Y, Z relative tip-sample drift via differential thermal expansion
  - Timed raster AFM scan distortion of a synthetic nanoparticle height map
  - Ridge state-space drift estimator trained on Programme A and evaluated on held-out Programme B
"""
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import map_coordinates


def heater_power(t, prog):
    """Piecewise heating programme: ramp up, constant hold, cool down."""
    t_heat, t_hold, p_max = prog["t_heat"], prog["t_hold"], prog["p_max"]
    if t < t_heat:
        return p_max * (t / t_heat)
    if t < t_heat + t_hold:
        return p_max
    return 0.0


def simulate_thermal_rc(t_eval, prog, rng):
    """3-node RC network: C1 (stage), C2 (holder), C3 (scanner/frame)."""
    # Thermal capacitances (J/K) and conductances (W/K)
    C = np.array([12.0, 45.0, 140.0])
    g12, g23 = 0.25, 0.12
    g1a, g2a, g3a = 0.08, 0.10, 0.15  # ambient losses

    def rhs(t, dT):
        P = heater_power(t, prog)
        d1 = (P - g12 * (dT[0] - dT[1]) - g1a * dT[0]) / C[0]
        d2 = (g12 * (dT[0] - dT[1]) - g23 * (dT[1] - dT[2]) - g2a * dT[1]) / C[1]
        d3 = (g23 * (dT[1] - dT[2]) - g3a * dT[2]) / C[2]
        return [d1, d2, d3]

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), [0.0, 0.0, 0.0], t_eval=t_eval, rtol=1e-6, atol=1e-8)
    dT = sol.y.T  # (N, 3)

    # 4 virtual sensors on the sample holder (weighted mix of states + noise, 0.02 K std)
    W_sens = np.array([
        [0.85, 0.15, 0.00],  # S1: near heater/stage
        [0.45, 0.55, 0.00],  # S2: mid holder
        [0.15, 0.75, 0.10],  # S3: outer holder
        [0.05, 0.45, 0.50],  # S4: holder-scanner interface
    ])
    sensors = dT @ W_sens.T + rng.normal(0.0, 0.02, size=(len(t_eval), 4))

    # Differential thermal expansion -> relative tip-sample drift in nm (X, Y, Z)
    # Slow scanner relaxation opposes fast stage expansion -> non-monotonic drift during hold!
    A_drift = np.array([
        [18.0,  26.0, -32.0],  # X drift (nm/K)
        [-10.0, 22.0, -18.0],  # Y drift (nm/K)
        [35.0, -15.0, -28.0],  # Z drift (nm/K)
    ])
    drift_nm = dT @ A_drift.T  # (N, 3)
    return dT, sensors, drift_nm


def make_reference_surface(grid_n=128, fov_nm=1000.0):
    x = np.linspace(0, fov_nm, grid_n, endpoint=False)
    X, Y = np.meshgrid(x, x)
    z = np.zeros_like(X)
    # 3x3 array of Gaussian calibration pillars (height 20 nm, sigma 35 nm)
    for cx in (220, 500, 780):
        for cy in (220, 500, 780):
            z += 20.0 * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * 35.0 ** 2))
    return z


def warp_afm_scan(z_ref, drift_nm, fov_nm=1000.0):
    """Apply time-ordered raster drift (N = H*W) to reference height map."""
    H, W = z_ref.shape
    px_nm = fov_nm / W
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    dx_px = drift_nm[:, 0].reshape(H, W) / px_nm
    dy_px = drift_nm[:, 1].reshape(H, W) / px_nm
    dz_nm = drift_nm[:, 2].reshape(H, W)
    z_dist = map_coordinates(z_ref, [yy + dy_px, xx + dx_px], order=1, mode="nearest") + dz_nm
    return z_dist


def main():
    t0 = time.time()
    rng = np.random.default_rng(7)
    grid_n = 128
    fov_nm = 1000.0
    scan_duration_s = 600.0  # 10 min AFM scan
    n_px = grid_n * grid_n
    t_eval = np.linspace(0.0, scan_duration_s, n_px)

    prog_A = {"name": "Prog A (train: 120s ramp, 240s hold, 2.5W)", "t_heat": 120.0, "t_hold": 240.0, "p_max": 2.5}
    prog_B = {"name": "Prog B (held-out: 45s ramp, 180s hold, 3.2W)", "t_heat": 45.0, "t_hold": 180.0, "p_max": 3.2}

    z_ref = make_reference_surface(grid_n, fov_nm)
    dT_A, sens_A, drift_A = simulate_thermal_rc(t_eval, prog_A, rng)
    dT_B, sens_B, drift_B = simulate_thermal_rc(t_eval, prog_B, rng)

    z_dist_A = warp_afm_scan(z_ref, drift_A, fov_nm)
    z_dist_B = warp_afm_scan(z_ref, drift_B, fov_nm)

    # Fit ridge estimator (4 sensors + their temporal derivatives -> X, Y, Z drift) on Prog A, test on Prog B
    dt = t_eval[1] - t_eval[0]
    X_A = np.hstack([sens_A, np.gradient(sens_A, dt, axis=0)])
    X_B = np.hstack([sens_B, np.gradient(sens_B, dt, axis=0)])
    lam = 1e-2
    W_hat = np.linalg.solve(X_A.T @ X_A + lam * np.eye(X_A.shape[1]), X_A.T @ drift_A)
    pred_A = X_A @ W_hat
    pred_B = X_B @ W_hat

    # Compensated scan on Prog B using estimated drift
    z_corr_B = warp_afm_scan(z_ref, drift_B - pred_B, fov_nm)

    print(f"Thermal Drift Digital Twin: {grid_n}x{grid_n} scan ({fov_nm:.0f} nm FOV, {scan_duration_s:.0f} s)")
    for prog, dT, drift, z_d in [(prog_A, dT_A, drift_A, z_dist_A), (prog_B, dT_B, drift_B, z_dist_B)]:
        max_lat = float(np.sqrt(drift[:, 0] ** 2 + drift[:, 1] ** 2).max())
        max_z = float(np.abs(drift[:, 2]).max())
        img_rmse = float(np.sqrt(np.mean((z_d - z_ref) ** 2)))
        print(f"\n=== {prog['name']}")
        print(f"peak dT (stage/holder/scanner): {dT[:,0].max():.2f} / {dT[:,1].max():.2f} / {dT[:,2].max():.2f} K")
        print(f"max lateral drift = {max_lat:.2f} nm, max |Z| drift = {max_z:.2f} nm, distorted-scan RMSE = {img_rmse:.3f} nm")

    rmse_A = np.sqrt(np.mean((pred_A - drift_A) ** 2, axis=0))
    rmse_B = np.sqrt(np.mean((pred_B - drift_B) ** 2, axis=0))
    corr_rmse_B = float(np.sqrt(np.mean((z_corr_B - z_ref) ** 2)))
    uncorr_rmse_B = float(np.sqrt(np.mean((z_dist_B - z_ref) ** 2)))
    print(f"\n=== Sensor-to-drift estimator (trained on Prog A, tested on held-out Prog B)")
    print(f"Prog A drift RMSE (X/Y/Z nm): {rmse_A[0]:.3f} / {rmse_A[1]:.3f} / {rmse_A[2]:.3f}")
    print(f"Prog B drift RMSE (X/Y/Z nm): {rmse_B[0]:.3f} / {rmse_B[1]:.3f} / {rmse_B[2]:.3f}")
    print(f"Prog B scan RMSE: uncorrected = {uncorr_rmse_B:.3f} nm -> sensor-compensated = {corr_rmse_B:.3f} nm "
          f"({(1.0 - corr_rmse_B / uncorr_rmse_B) * 100:.1f}% reduction)")
    print(f"wall time {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
