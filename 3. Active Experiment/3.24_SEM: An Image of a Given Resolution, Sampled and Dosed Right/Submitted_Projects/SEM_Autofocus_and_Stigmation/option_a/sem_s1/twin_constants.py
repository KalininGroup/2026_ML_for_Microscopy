"""Calibration constants for the baseline and experimental solvers, read from the default instrument profile.

The submission (solvers/rose_adaptive.py) reads the profile directly; this module only keeps the
older solvers working without their own copies of the numbers.
"""
from sem_s1.common import REF_WIDTH_M
from sem_s1.profile import load_instrument

_TOOL = load_instrument()
STIG_M = _TOOL.stig_matrix                       # um of line-focus separation per % of stigmator
SCAN_DWELL = _TOOL.dwell                         # s per pixel for CMD_SCANRATE0..15


def set_mag_for_pixel(twin, px_m, width):
    twin.Set("AP_MAG", REF_WIDTH_M / (width * px_m))
