"""Forecast coefficients from separate simulation fits."""
from pathlib import Path
import numpy as np
from . import controller as compact
from ..integrity import numeric
from ._pins import PINS
Q=numeric(Path(__file__).parent,'quadratic.json',PINS)
TREE=compact.load()
I,J=np.triu_indices(15)
