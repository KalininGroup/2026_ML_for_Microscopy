"""Thermal-drift digital twin for Challenge 2.10 (team MTC).

Scientific project title: Modeling Time-Dependent Thermal Drift and
Raster-Scan Distortion in Atomic Force Microscopy.
"""

from .pipeline import SimulationResult, simulate, summarize_simulation, run_sweeps
from .raster import RasterGeometry, ScanData, build_scan, image_metrics, inject_uniform_shift, phase_correlation_shift
from .surface import SurfaceReference, evaluate_surface_features, roughness_field
from .thermal import Programme, SensorBank, ThermalRCNetwork
from .mechanics import DriftModel

__all__ = [
    "Programme",
    "ThermalRCNetwork",
    "SensorBank",
    "DriftModel",
    "SurfaceReference",
    "RasterGeometry",
    "ScanData",
    "SimulationResult",
    "simulate",
    "summarize_simulation",
    "run_sweeps",
    "build_scan",
    "inject_uniform_shift",
    "image_metrics",
    "phase_correlation_shift",
    "evaluate_surface_features",
    "roughness_field",
]

__version__ = "1.0.0"
