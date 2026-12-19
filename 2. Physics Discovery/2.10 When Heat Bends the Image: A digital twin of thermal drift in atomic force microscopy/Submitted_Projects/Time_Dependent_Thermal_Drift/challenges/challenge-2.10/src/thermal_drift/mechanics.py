"""Linear thermomechanical mapping from internal node temperatures to drift.

Sign convention
---------------
All temperatures in the state vector passed here are *excess* temperatures
(theta = T - T_ambient, in K).  The 3 x 4 matrix ``B`` has units micrometre
per kelvin (um/K) and maps excess node temperatures to the relative
tip-sample displacement:

    d_um(t) = B @ theta(t)          [um]
    d_z_nm(t) = 1000 * d_z_um(t)    [nm]

Reported displacement is the *apparent surface displacement relative to the
tip*, i.e. ``d = u_surface - u_tip``:

* ``d_x > 0``: surface features appear shifted toward +x (right in maps).
* ``d_y > 0``: surface features appear shifted toward +y (up in maps with
  increasing y upward).
* ``d_z > 0``: the surface appears higher relative to the tip, so the
  recorded topography is increased by ``d_z`` (features raised).

For the illustrative parameter set, expansion of the sample/holder and
stage raises the surface (+z) and moves it laterally (+x,+y); expansion of
the scanner/cantilever path is assigned coefficients of the opposite sign
for apparent lateral shift and z.  The coefficients are *assumed effective
lever-arm/expansion terms*, chosen to be physically plausible and
interpretable, and are not measurements of a real instrument.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

AXES: tuple[str, ...] = ("x", "y", "z")


@dataclass(frozen=True)
class DriftModel:
    """Linear map from nodal excess temperatures to x/y/z drift."""

    node_ids: tuple[str, ...]
    coeff_um_per_K: np.ndarray  # shape (3, 4), axes x,y,z; units um/K
    status: str = "illustrative assumed parameters (not calibrated)"

    @classmethod
    def from_config(cls, model_cfg: Mapping[str, Any], node_ids: Sequence[str]) -> "DriftModel":
        raw = model_cfg.get("thermomechanical_coefficients_um_per_K")
        if not isinstance(raw, Mapping):
            raise ValueError("model config needs 'thermomechanical_coefficients_um_per_K'.")
        rows = []
        for axis in AXES:
            if axis not in raw:
                raise ValueError(f"Missing thermomechanical coefficients for axis {axis!r}.")
            axis_map = raw[axis]
            missing = [n for n in node_ids if n not in axis_map]
            if missing:
                raise ValueError(f"Axis {axis}: missing node coefficients {missing}.")
            row = [float(axis_map[n]) for n in node_ids]
            if not np.all(np.isfinite(row)):
                raise ValueError(f"Axis {axis}: coefficients must be finite.")
            rows.append(row)
        return cls(
            node_ids=tuple(node_ids),
            coeff_um_per_K=np.asarray(rows, dtype=float),
            status=str(model_cfg.get("metadata", {}).get("parameter_status", "illustrative assumed parameters")),
        )

    def displacement_um(self, theta_excess: np.ndarray) -> np.ndarray:
        """Return displacement in um with last axis [dx, dy, dz]."""
        th = np.asarray(theta_excess, dtype=float)
        if th.shape[-1] != len(self.node_ids):
            raise ValueError(f"Expected last dimension {len(self.node_ids)} for excess temperature.")
        return th @ self.coeff_um_per_K.T

    def displacement_components(self, theta_excess: np.ndarray) -> dict[str, np.ndarray]:
        """Return native-unit drift components: dx_um, dy_um, dz_nm and also dz_um."""
        d_um = self.displacement_um(theta_excess)
        return {
            "dx_um": d_um[..., 0],
            "dy_um": d_um[..., 1],
            "dz_um": d_um[..., 2],
            "dz_nm": 1000.0 * d_um[..., 2],
        }

    def rate_components(self, theta_dot_excess_per_s: np.ndarray) -> dict[str, np.ndarray]:
        """Return time derivatives in native units per second."""
        r_um = self.displacement_um(theta_dot_excess_per_s)
        return {
            "dx_dot_um_per_s": r_um[..., 0],
            "dy_dot_um_per_s": r_um[..., 1],
            "dz_dot_um_per_s": r_um[..., 2],
            "dz_dot_nm_per_s": 1000.0 * r_um[..., 2],
        }

    def table_rows(self) -> list[dict[str, Any]]:
        rows = []
        for ia, axis in enumerate(AXES):
            for inode, node in enumerate(self.node_ids):
                rows.append(
                    {
                        "axis": axis,
                        "node": node,
                        "coefficient_um_per_K": float(self.coeff_um_per_K[ia, inode]),
                        "coefficient_nm_per_K": float(1000.0 * self.coeff_um_per_K[ia, inode]),
                    }
                )
        return rows
