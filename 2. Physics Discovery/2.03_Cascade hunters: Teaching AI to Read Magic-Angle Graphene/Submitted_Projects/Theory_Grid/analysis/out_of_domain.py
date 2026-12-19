from pathlib import Path

import numpy as np
import torch

from cascade_sol.config import Config
from cascade_sol.data.canonical import FILLING, canonical_map
from cascade_sol.data.simulate import load_or_simulate
from cascade_sol.data.sources import CascadeMap, load_ipt, load_qmc, load_sample
from cascade_sol.models.cascade_model import CascadeModel
from cascade_sol.posterior import DEVICE, cascade_probabilities, load_model
from cascade_sol.scoring import to_answers

RUN_FOLDERS = (Path("runs/nfm"), Path("runs/classifier"))
SIMULATED_MAP_COUNT = 1000


def main() -> None:
    sources = {
        "IPT (truth: 1.06, 6, 0.8)": load_ipt("th1.06_xi10_eps6"),
        "QMC (truth: 1.05, 6, 0.8)": load_qmc("11.6 K"),
        "Wong 2020": load_sample("wong2020", "fig1c_low_res"),
        "Wong 2020, fine scan": load_sample("wong2020", "fig1c_high_res"),
        "Oh 2021 (same device)": load_sample("oh2021", "fig1c"),
        "Choi 2021": load_sample("choi2021natphys", "fig4a"),
    }
    maps = np.stack([to_network_input(source) for source in sources.values()])
    for run_folder in RUN_FOLDERS:
        print(run_folder.name)
        print_answers(load_model(run_folder), list(sources), maps)


def print_answers(model: CascadeModel, names: list[str], maps: np.ndarray) -> None:
    distances = distances_from_simulated_maps(model, maps)
    probabilities = cascade_probabilities(model, maps)
    answers = to_answers(probabilities)

    for row, name in enumerate(names):
        answer = answers[row]
        parameters = f"theta {answer['theta']:.2f}, eps {answer['eps']:.0f}, w0/w1 {answer['w0w1']}"
        stated_probability = f"probability {probabilities[row].max():.2f}"
        print(f"    {name:26s} {parameters}, {stated_probability}, distance {distances[row]:.1f}")


def to_network_input(source: CascadeMap) -> np.ndarray:
    image = canonical_map(source.didv, source.energy_mev, source.filling)
    beyond_flat_bands = np.abs(FILLING) > 4
    image[:, beyond_flat_bands] = np.nan
    return image


def distances_from_simulated_maps(model: CascadeModel, maps: np.ndarray) -> np.ndarray:
    simulated_maps = load_or_simulate(Config(name="nfm").validation_maps)["map"]
    simulated_features = compute_features(model, simulated_maps[:SIMULATED_MAP_COUNT])
    distances = pairwise_distances(compute_features(model, maps), simulated_features)

    distances_among_simulated = pairwise_distances(simulated_features, simulated_features)
    np.fill_diagonal(distances_among_simulated, np.inf)
    typical_distance = np.quantile(distances_among_simulated.min(axis=1), 0.99)
    return distances.min(axis=1) / typical_distance


@torch.no_grad()
def compute_features(model: CascadeModel, maps: np.ndarray) -> np.ndarray:
    return model.extract_features(torch.tensor(maps, device=DEVICE)).cpu().numpy()


def pairwise_distances(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.linalg.norm(first[:, None] - second[None], axis=-1)


if __name__ == "__main__":
    main()
