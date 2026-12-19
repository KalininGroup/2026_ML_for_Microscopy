import cascade_hunters as ch
import numpy as np

PARAMETER_NAMES = ["theta", "eps", "w0w1"]
GRID_CENTRE = np.array([1.05, 7.0, 0.8])
GRID_STEP = np.array([0.02, 1.0, 0.1])

_CASCADES = ch.theory_index()
CASCADE_NAMES = [cascade["name"] for cascade in _CASCADES]
GRID_POINTS = np.array([[cascade[name] for name in PARAMETER_NAMES] for cascade in _CASCADES])


def to_labels(parameters: np.ndarray) -> np.ndarray:
    return (parameters - GRID_CENTRE) / GRID_STEP
