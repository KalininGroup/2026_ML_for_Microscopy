import numpy as np
from cascade_hunters.forward import DV as GATE_VOLTS_PER_ELECTRON
from cascade_hunters.forward import Grid

STM_GRID = Grid.like("wong2020-low")
_LARGEST_SIMULATED_GATE_VOLTAGE = 45
_SIMULATED_GATES = STM_GRID.gate[np.abs(STM_GRID.gate) <= _LARGEST_SIMULATED_GATE_VOLTAGE]

BIAS_MV = STM_GRID.bias
FILLING = _SIMULATED_GATES / GATE_VOLTS_PER_ELECTRON


def canonical_map(didv: np.ndarray, bias_mv: np.ndarray, filling: np.ndarray) -> np.ndarray:
    bias_weights = _resampling_weights(bias_mv, BIAS_MV)
    filling_weights = _resampling_weights(filling, FILLING)
    resampled = bias_weights @ didv @ filling_weights.T

    measured_rows = np.isfinite(bias_weights).all(axis=1)
    column_means = resampled[measured_rows].mean(axis=0)
    return (resampled / column_means).astype(np.float32)


def canonical_pseudo_experiment(experiment: dict[str, np.ndarray]) -> np.ndarray:
    nominal_filling = experiment["gate"] / GATE_VOLTS_PER_ELECTRON
    return canonical_map(experiment["didv"], experiment["bias"], nominal_filling)


def _resampling_weights(source_axis: np.ndarray, target_axis: np.ndarray) -> np.ndarray:
    source_step = source_axis[1] - source_axis[0]
    target_step = target_axis[1] - target_axis[0]
    kernel_width = max(source_step, target_step)
    distances = np.abs(target_axis[:, None] - source_axis)
    weights = np.clip(1 - distances / kernel_width, 0, None)

    first_measured = source_axis[0] - source_step / 2
    last_measured = source_axis[-1] + source_step / 2
    is_measured = (first_measured < target_axis) & (target_axis < last_measured)
    weights[~is_measured] = np.nan
    return weights / weights.sum(axis=1, keepdims=True)
