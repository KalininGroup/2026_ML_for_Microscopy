"""Self-contained reward model per agent, saved as JSON; scores raw 20×20 patches."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from src.data.feature_table import chosen_of, design
from src.data.loading import RESULTS
from src.features.patch import describe
from src.features.sets import LINEAR, POOL, SQUARED
from src.models.choice import fit_weights, select_penalty
from src.models.selection import forward_select

MODELS = RESULTS / "final" / "models"


@dataclass
class RewardModel:
    agent: str
    kind: str # "full" (all 21 terms) or "compact" (selected terms)
    terms: list[str]
    weights: list[float]
    penalty: float
    mu: dict[str, float] # mean / sd of the linear features over the training candidates
    sd: dict[str, float]
    sq_mu: dict[str, float] # mean / sd of the squared standardized features
    sq_sd: dict[str, float]

    @classmethod
    def fit(cls, table: pd.DataFrame, trace: str, kind: str = "full") -> "RewardModel":
        mu, sd = table[LINEAR].mean(), table[LINEAR].std()
        squares = ((table[SQUARED] - mu[SQUARED]) / sd[SQUARED]) ** 2
        model = cls(trace, kind, list(POOL), [], 0.0, mu.to_dict(), sd.to_dict(),
                    {f"{f}^2": squares[f].mean() for f in SQUARED}, {f"{f}^2": squares[f].std() for f in SQUARED})
        m = (table["trace"] == trace).to_numpy()
        X = design(model.standardize(table[m]), POOL)
        chosen = chosen_of(table, trace)
        subset, penalty = forward_select(X, chosen, POOL) if kind == "compact" else (list(range(len(POOL))), select_penalty(X, chosen))
        model.terms = [POOL[k] for k in subset]
        model.weights = fit_weights(X[:, :, subset], chosen, penalty).tolist()
        model.penalty = penalty
        return model

    def standardize(self, features: pd.DataFrame) -> pd.DataFrame:
        z = (features[LINEAR] - pd.Series(self.mu)) / pd.Series(self.sd)
        squares = pd.DataFrame({f"{f}^2": (z[f] ** 2 - self.sq_mu[f"{f}^2"]) / self.sq_sd[f"{f}^2"] for f in SQUARED},
                               index=z.index)
        return pd.concat([z, squares], axis=1)[POOL].fillna(0.0)

    def scores(self, patches: np.ndarray) -> np.ndarray:
        """Reward of each patch; patches shaped (n, 20, 20)."""
        features = pd.DataFrame([describe(p) for p in np.asarray(patches, dtype=float)])
        return self.standardize(features)[self.terms].to_numpy() @ np.asarray(self.weights)

    def predict(self, candidates: np.ndarray) -> tuple[int, np.ndarray]:
        """Predicted pick and probabilities for one decision step (20 candidate patches)."""
        p = softmax(self.scores(candidates))
        return int(np.argmax(p)), p

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RewardModel":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
