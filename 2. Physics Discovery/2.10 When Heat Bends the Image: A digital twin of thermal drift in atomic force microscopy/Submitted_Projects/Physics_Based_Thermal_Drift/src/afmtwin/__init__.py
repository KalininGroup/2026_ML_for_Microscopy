"""afmtwin: a digital twin of thermal drift in AFM.

Two layers:
  * truth  -- a higher-fidelity synthetic "instrument" (5-node RC network with a PI-controlled
              heater, temperature-dependent losses, clamp backlash, creep and stochastic drift).
              It plays the role of the real microscope and is only accessed through
              limited observations (holder sensors, cantilever f0, AFM images).
  * reduced -- the identified digital twin: interpretable exponential thermal modes plus a
              linear term, calibrated (least squares + MCMC) from those limited observations.
"""

__version__ = "0.1.0"
