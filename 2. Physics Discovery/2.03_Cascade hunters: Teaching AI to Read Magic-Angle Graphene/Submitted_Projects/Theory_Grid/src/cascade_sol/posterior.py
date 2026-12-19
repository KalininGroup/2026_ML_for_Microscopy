from pathlib import Path

import numpy as np
import torch

from cascade_sol.config import Config
from cascade_sol.data.canonical import BIAS_MV, FILLING
from cascade_sol.data.labels import GRID_POINTS, to_labels
from cascade_sol.models.cascade_model import CascadeModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_MAPS_PER_BATCH = 500


def build_model(config: Config) -> CascadeModel:
    map_shape = (len(BIAS_MV), len(FILLING))
    grid_labels = torch.tensor(to_labels(GRID_POINTS), dtype=torch.float32)
    return CascadeModel(config, map_shape, grid_labels).to(DEVICE)


def load_model(run_folder: Path) -> CascadeModel:
    config = Config.model_validate_json((run_folder / "config.json").read_text())
    model = build_model(config)
    model.load_state_dict(torch.load(run_folder / "model.pt", map_location=DEVICE))
    return model.eval()


@torch.no_grad()
def cascade_probabilities(model: CascadeModel, maps: np.ndarray) -> np.ndarray:
    log_probabilities = []
    for start in range(0, len(maps), _MAPS_PER_BATCH):
        batch = torch.tensor(maps[start : start + _MAPS_PER_BATCH], device=DEVICE)
        log_probabilities.append(model.log_posterior(batch))
    return torch.cat(log_probabilities).exp().cpu().numpy()
