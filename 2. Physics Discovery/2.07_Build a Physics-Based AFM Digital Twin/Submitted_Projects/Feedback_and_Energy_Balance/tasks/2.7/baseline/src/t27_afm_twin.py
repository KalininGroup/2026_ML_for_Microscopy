"""Task 2.7 baseline: Physics-based AFM Digital Twin with Python API.
Models:
  1. Synthetic 2D surface height + Young's modulus map (step + nanoparticles + background roughness)
  2. Spherical/parabolic tip-sample geometric convolution (morphological dilation)
  3. Contact-mode Hertzian elastic indentation + discrete-time PI feedback controller along fast-scan lines
  4. Thermal/detector Gaussian noise
Demonstrates how tip radius, scan speed, and setpoint force change the measured topography.
"""
import time
import numpy as np


class AFMDigitalTwin:
    def __init__(self, grid_n=128, scan_size_nm=500.0, k_cantilever=0.5, rng_seed=42):
        self.grid_n = grid_n
        self.scan_size_nm = scan_size_nm
        self.dx_nm = scan_size_nm / grid_n
        self.k_cantilever = k_cantilever  # N/m
        self.rng = np.random.default_rng(rng_seed)

    def make_sample(self):
        """Return (height_nm, E_eff_GPa) 2D arrays on [0, scan_size_nm]^2."""
        x = np.linspace(0, self.scan_size_nm, self.grid_n, endpoint=False)
        X, Y = np.meshgrid(x, x)
        # Terrace step (8 nm) + 4 hemispherical nanoparticles (height 12-18 nm, radius 15-22 nm) + roughness
        z = np.where(X > 250.0, 8.0, 0.0)
        E = np.where(X > 250.0, 5.0, 2.0)  # GPa (stiffer terrace vs softer substrate)
        particles = [(110, 120, 18, 15.0, 0.8), (150, 350, 22, 18.0, 0.8),
                     (340, 180, 15, 12.0, 10.0), (390, 360, 20, 16.0, 10.0)]
        for cx, cy, rad, h, mod in particles:
            r2 = (X - cx) ** 2 + (Y - cy) ** 2
            inside = r2 < rad ** 2
            z = np.where(inside, z + h * np.sqrt(np.maximum(0.0, 1.0 - r2 / rad ** 2)), z)
            E = np.where(inside, mod, E)
        z += self.rng.normal(0.0, 0.15, size=z.shape)
        return z, E

    def _tip_dilation(self, z_nm, tip_radius_nm):
        """Morphological dilation by a parabolic tip z_tip(r) = -r^2 / (2 R)."""
        half_w = max(1, int(np.ceil(np.sqrt(2.0 * tip_radius_nm * 25.0) / self.dx_nm)))
        half_w = min(half_w, 12)
        offsets = np.arange(-half_w, half_w + 1) * self.dx_nm
        ox, oy = np.meshgrid(offsets, offsets)
        tip_drop = (ox ** 2 + oy ** 2) / (2.0 * tip_radius_nm)
        pad = half_w
        z_pad = np.pad(z_nm, pad, mode="edge")
        H, W = z_nm.shape
        dilated = np.full_like(z_nm, -np.inf)
        for iy in range(2 * pad + 1):
            for ix in range(2 * pad + 1):
                cand = z_pad[iy:iy + H, ix:ix + W] - tip_drop[iy, ix]
                dilated = np.maximum(dilated, cand)
        return dilated

    def scan(self, z_true_nm, E_eff_GPa, tip_radius_nm=10.0, setpoint_nN=5.0,
             scan_speed_um_s=2.0, kp=0.35, ki=0.25, noise_nm=0.10):
        """Run a contact-mode AFM scan with tip convolution, Hertz indentation, and PI feedback."""
        t0 = time.perf_counter()
        # 1. Geometric tip dilation
        z_dil = self._tip_dilation(z_true_nm, tip_radius_nm)
        # 2. Hertzian elastic indentation delta = (3 F / (4 E* sqrt(R)))^(2/3)
        # Units: F in nN (1e-9 N), E* in GPa (1e9 Pa), R in nm (1e-9 m) -> delta in nm:
        # F / (E* sqrt(R)) has units 1e-9 / (1e9 * 1e-4.5) = 1e-13.5 m^(3/2); in nm^(3/2): * 1e13.5 -> exact!
        delta_nm = (3.0 * setpoint_nN / (4.0 * E_eff_GPa * np.sqrt(tip_radius_nm))) ** (2.0 / 3.0)
        z_target = z_dil - delta_nm

        # 3. Discrete-time PI feedback along each fast-scan line (dt = dx / v)
        dt_ms = (self.dx_nm * 1e-3) / scan_speed_um_s * 1e3  # ms per pixel
        # Normalized loop gain scales inversely with scan speed (finite bandwidth)
        gain_scale = np.clip(dt_ms / 2.0, 0.08, 1.0)
        kp_eff = kp * gain_scale
        ki_eff = ki * gain_scale

        H, W = z_target.shape
        z_meas = np.zeros_like(z_target)
        err_map = np.zeros_like(z_target)
        for row in range(H):
            z_piezo = z_target[row, 0]
            integ = 0.0
            for col in range(W):
                err = z_target[row, col] - z_piezo
                integ += err
                z_piezo += kp_eff * err + ki_eff * integ
                z_meas[row, col] = z_piezo
                err_map[row, col] = err
        z_meas += self.rng.normal(0.0, noise_nm, size=z_meas.shape)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return {
            "z_dilated": z_dil,
            "z_target": z_target,
            "z_measured": z_meas,
            "tracking_error": err_map,
            "scan_compute_ms": elapsed_ms,
        }


def main():
    t0 = time.time()
    twin = AFMDigitalTwin(grid_n=128, scan_size_nm=500.0, rng_seed=42)
    z_true, E_map = twin.make_sample()
    configs = [
        ("nominal (R=5nm, v=1um/s, F=2nN) ", dict(tip_radius_nm=5.0,  setpoint_nN=2.0,  scan_speed_um_s=1.0)),
        ("blunt   (R=25nm, v=1um/s, F=2nN)", dict(tip_radius_nm=25.0, setpoint_nN=2.0,  scan_speed_um_s=1.0)),
        ("fast    (R=5nm, v=10um/s, F=2nN)", dict(tip_radius_nm=5.0,  setpoint_nN=2.0,  scan_speed_um_s=10.0)),
        ("high-F  (R=5nm, v=1um/s, F=20nN)", dict(tip_radius_nm=5.0,  setpoint_nN=20.0, scan_speed_um_s=1.0)),
    ]
    print(f"AFM Digital Twin smoke test: {twin.grid_n}x{twin.grid_n} grid, {twin.scan_size_nm:.0f} nm FOV "
          f"(dx={twin.dx_nm:.2f} nm)")
    for label, kw in configs:
        out = twin.scan(z_true, E_map, **kw)
        dil_rmse = float(np.sqrt(np.mean((out["z_dilated"] - z_true) ** 2)))
        tot_rmse = float(np.sqrt(np.mean((out["z_measured"] - z_true) ** 2)))
        trk_rmse = float(np.sqrt(np.mean(out["tracking_error"] ** 2)))
        print(f"{label} | tip-dil RMSE = {dil_rmse:.3f} nm | PI track RMSE = {trk_rmse:.3f} nm "
              f"| total RMSE = {tot_rmse:.3f} nm | scan_ms = {out['scan_compute_ms']:.1f} ms")
    print(f"wall time {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
