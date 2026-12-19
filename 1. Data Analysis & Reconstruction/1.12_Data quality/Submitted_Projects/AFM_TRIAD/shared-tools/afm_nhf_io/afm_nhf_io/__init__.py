"""Shared NHF reader utilities for the Microscopy Hackathon 3 AFM mini projects.

The heavy lifting is done by the independently maintained NSFopen reader
(version pinned in pyproject.toml).  This package only adds a small, explicit
interface: physical-unit images as 2-D arrays, lazy blocks of calibrated
WaveMode NMA force curves, and a fast metadata summary.  No binary offsets are
guessed anywhere.
"""
from .reader import (
    NHFError,
    ImageData,
    NMAFile,
    inspect_nhf,
    load_image,
    metadata_summary,
    open_nma,
    official_reader_crosscheck,
)

__all__ = [
    "NHFError",
    "ImageData",
    "NMAFile",
    "inspect_nhf",
    "load_image",
    "metadata_summary",
    "open_nma",
    "official_reader_crosscheck",
]
__version__ = "0.1.0"
