import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple


@dataclass
class SimulationConfig:
    grid_a: Tuple[float, float, float] = (18.0, 0.0, 0.0)
    grid_b: Tuple[float, float, float] = (0.0, 18.0, 0.0)
    grid_c: Tuple[float, float, float] = (0.0, 0.0, 14.0)
    scan_min: Tuple[float, float, float] = (-8.0, -8.0, 6.9)
    scan_max: Tuple[float, float, float] = (8.0, 8.0, 7.9)
    scan_step: Tuple[float, float, float] = (0.1, 0.1, 0.1)

    probe_type: str = "O"
    tip_multipole: str = "dz2"
    tip_charge: float = -0.025
    klat: float = 0.34
    krad: float = 20.0
    r0_probe: Tuple[float, float, float] = (0.0, 0.0, 4.0)

    k0: float = 1800.0
    f0: float = 30300.0
    amplitude: float = 0.35  # PPAFM Fz2df expects peak-to-peak travel in angstroms.

    z_flatten_factor: float = 0.12
    z_anchor: str = "center"
    max_tilt_deg: float = 2.5
    random_xy_rotation: bool = True
    z_decay_angstrom: Optional[float] = None

    psf_sigma_px: float = 0.35
    row_flicker_ratio: float = 0.008
    detector_noise_ratio: float = 0.012

    disk_params: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "C":  (0.52, 0.85),
            "N":  (0.52, 0.85),
            "O":  (0.50, 0.80),
            "F":  (0.54, 0.90),
            "S":  (0.64, 1.05),
            "Cl": (0.68, 1.15),
            "Br": (0.76, 1.25),
            "I":  (0.84, 1.35),
        }
    )

    grid_origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    periodic: bool = True
    scan_z_reference: str = "legacy"

    @classmethod
    def from_preset(cls, name: str = "default") -> "SimulationConfig":
        presets = {
            "default": cls(),
            "large": cls(
                grid_a=(22.0, 0.0, 0.0),
                grid_b=(0.0, 22.0, 0.0),
                scan_min=(-10.0, -10.0, 6.9),
                scan_max=(10.0, 10.0, 7.9),
            ),
            "fast": cls(
                scan_min=(-8.0, -8.0, 7.0),
                scan_max=(8.0, 8.0, 7.8),
                scan_step=(0.125, 0.125, 0.1),
            ),
            "ai_3d": cls(
                grid_a=(22.0, 0.0, 0.0),
                grid_b=(0.0, 22.0, 0.0),
                grid_c=(0.0, 0.0, 16.0),
                scan_min=(-9.525, -9.525, 6.70),
                scan_max=(9.525, 9.525, 8.35),
                scan_step=(0.15, 0.15, 0.15),
                z_flatten_factor=0.65,
                z_anchor="top",
                max_tilt_deg=4.0,
                z_decay_angstrom=1.6,
            ),
        }
        if name not in presets:
            raise ValueError(f"Unknown preset '{name}'. Available: {', '.join(presets)}")
        return presets[name]

    def to_params_ini(self) -> str:
        return (
            f"probeType       {self.probe_type}\n"
            f"charge          {self.tip_charge}\n"
            f"klat            {self.klat}\n"
            f"krad            {self.krad}\n"
            f"r0Probe         {self.r0_probe[0]}   {self.r0_probe[1]}   {self.r0_probe[2]}\n"
            f"PBC             {self.periodic}\n"
            f"gridO           {self.grid_origin[0]}   {self.grid_origin[1]}   {self.grid_origin[2]}\n"
            f"gridA           {self.grid_a[0]}   {self.grid_a[1]}   {self.grid_a[2]}\n"
            f"gridB           {self.grid_b[0]}   {self.grid_b[1]}   {self.grid_b[2]}\n"
            f"gridC           {self.grid_c[0]}   {self.grid_c[1]}   {self.grid_c[2]}\n"
            f"scanMin         {self.scan_min[0]}  {self.scan_min[1]}   {self.scan_min[2]}\n"
            f"scanMax         {self.scan_max[0]}   {self.scan_max[1]}   {self.scan_max[2]}\n"
            f"scanStep        {self.scan_step[0]}   {self.scan_step[1]}   {self.scan_step[2]}\n"
        )

    def save_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
