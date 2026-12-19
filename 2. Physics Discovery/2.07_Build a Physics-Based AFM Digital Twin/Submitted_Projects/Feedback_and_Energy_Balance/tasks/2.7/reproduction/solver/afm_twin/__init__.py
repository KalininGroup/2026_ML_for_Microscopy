"""afm_twin: runnable AFM digital twin (contact and tapping mode). SIMULATION ONLY: nothing here was tested on a real instrument.
Quick start:
    from afm_twin import Sample, Tip, Material, Contact, Tapping, scan
    smp = Sample.particles(seed=1, size_nm=600)
    res = scan(smp, Tip(radius_nm=15), Material(E_star=1.0), Contact(setpoint_nN=2.0, speed_nm_s=3000, gain_per_s=3000))
    res.height_trace, res.height_retrace, res.error_trace, res.peak_force, res.height_error_rms()
"""
from .core import Sample, Tip, Material, Cantilever, Contact, Tapping, Instrument, Drift, scan, Result, contact_stability_limit

from . import contact, tapping, _native
backend = contact.BACKEND
