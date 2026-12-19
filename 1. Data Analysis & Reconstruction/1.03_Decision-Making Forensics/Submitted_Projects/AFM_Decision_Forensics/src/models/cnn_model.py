"""Trains (CPU) and loads the CNN scorers used by the blended predictor.

Run: python -m src.models.cnn_model → results/final/models/cnn_<trace>_seed<k>.pt"""

import numpy as np
import torch
from scipy.special import log_softmax

from src.data.feature_table import chosen_of, load_table
from src.data.loading import GPT_TRACES, PATCH
from src.models.black_box import DEVICE, PatchScorer, train_scorer, window_pixels
from src.models.reward_model import MODELS

SEEDS = 3


def path(trace: str, seed: int):
    return MODELS / f"cnn_{trace}_seed{seed}.pt"


def train_and_save(trace: str) -> None:
    table = load_table()
    m = (table["trace"] == trace).to_numpy()
    pixels = torch.tensor(window_pixels(table.loc[m, "row"].to_numpy(), table.loc[m, "col"].to_numpy())
                          .reshape(-1, 20, PATCH, PATCH), dtype=torch.float32, device=DEVICE)
    chosen = torch.tensor(chosen_of(table, trace), device=DEVICE)
    no_features = torch.zeros(len(chosen), 20, 0, device=DEVICE)
    MODELS.mkdir(parents=True, exist_ok=True)
    for seed in range(SEEDS):
        torch.save(train_scorer(pixels, no_features, chosen, seed).state_dict(), path(trace, seed))
        print(f"Saved {path(trace, seed).name}", flush=True)


def cnn_log_probs(trace: str, candidates: np.ndarray) -> np.ndarray:
    """Average over seeds of the CNN's log-probabilities for one step's candidates."""
    x = torch.tensor(np.asarray(candidates, dtype=np.float32)[None], device=DEVICE)
    out = []
    for seed in range(SEEDS):
        model = PatchScorer(0).to(DEVICE)
        model.load_state_dict(torch.load(path(trace, seed), map_location=DEVICE))
        model.eval()
        with torch.no_grad():
            out.append(torch.log_softmax(model(x, torch.zeros(1, x.shape[1], 0, device=DEVICE))[0], 0).cpu().numpy())
    return np.mean(out, axis=0)


def blended(reward_scores: np.ndarray, cnn_log_p: np.ndarray) -> np.ndarray:
    """Probabilities of the 50/50 log-probability blend."""
    log_p = 0.5 * log_softmax(reward_scores) + 0.5 * cnn_log_p
    return np.exp(log_p - np.logaddexp.reduce(log_p))


if __name__ == "__main__":
    for trace in GPT_TRACES:
        train_and_save(trace)
