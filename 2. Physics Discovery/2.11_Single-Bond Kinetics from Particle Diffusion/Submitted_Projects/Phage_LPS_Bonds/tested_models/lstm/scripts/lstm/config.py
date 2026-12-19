"""Pydantic configuration for the LSTM experiments (challenge 2.11).

Each experiment is described by an ExperimentConfig (id + sub-configs), so runs
can be logged and reproduced. Design signatures; the model implementation lives
in model.py (later phases).
"""

from typing import Literal

from pydantic import BaseModel


class ModelConfig(BaseModel):
    """Sequence network architecture."""

    cell: Literal["lstm", "gru", "tcn"] = "lstm"
    hidden: int = 64
    layers: int = 1
    bidirectional: bool = True
    window: int = 32  # frames per sample
    # Where the labelled position sits in the window: "end" (window ends at i,
    # past only; the original design) or "center" (W//2 frames before i and the
    # rest after, so the model also sees the future, like the HMM).
    align: Literal["end", "center"] = "end"
    head: Literal["k", "delta_k", "ordinal"] = "k"
    dropout: float = 0.1


class TrainConfig(BaseModel):
    """Training hyperparameters."""

    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 30
    patience: int = 5  # early stopping
    seed: int = 0
    class_weights: bool = False  # inverse frequency (k=1 and k=6 are minority)


class AugConfig(BaseModel):
    """Trajectory augmentation (phase 3)."""

    dt_resample: float | None = None  # downsampling factor; 5.0 simulates dt=5.0
    noise_sigma_um: float | None = None  # injected localization noise sigma
    truncate: bool = False


class ExperimentConfig(BaseModel):
    """A full experiment: id + architecture + training + augmentation."""

    id: str
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    aug: AugConfig = AugConfig()
    notes: str = ""
