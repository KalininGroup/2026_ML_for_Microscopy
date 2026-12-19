from typing import Literal

from pydantic import BaseModel


class _Settings(BaseModel, frozen=True, extra="forbid"):
    pass


class SimulationConfig(_Settings):
    count: int = 100_000
    seed: int = 1


class BranchConfig(_Settings):
    energy_smoothing_mev: float = 2.0
    filling_smoothing: float = 0.05
    flat_band_limit_mev: float = 45.0
    neutral_filling_limit: float = 0.08
    fermi_level_tolerance_mev: float = 5.0
    far_branch_energies_mev: tuple[float, float] = (8.0, 35.0)
    far_branch_fillings: tuple[float, float] = (-2.5, -0.5)


class MaterialConfig(_Settings):
    theta: float = 1.05
    eps: float = 6.0
    w0w1: float = 0.8
    strain_percent: float = 0.0
    is_relaxed: bool = False
    temperature_kelvin: float = 11.6


class SolverConfig(_Settings):
    momentum_rings: int = 12
    frequencies: int = 400
    polynomials: int = 60
    time_points: int = 4001
    chains: int = 16
    seed: int = 1
    updates_per_measurement: int = 100
    warmup_measurements: int = 500
    measurements_per_iteration: int = 8000
    first_iterations: int = 16
    iterations: int = 10
    averaged_iterations: int = 5
    self_energy_tail_mev: tuple[float, float] = (150.0, 250.0)
    level_damping: float = 0.8
    largest_level_step_mev: float = 12.0
    smallest_informative_level_step_mev: float = 0.2
    first_electrons_per_mev: float = 0.05
    electrons_per_mev_range: tuple[float, float] = (0.008, 0.4)
    final_blocks: int = 20
    final_measurements_per_block: int = 10_000


class SpectrumConfig(_Settings):
    polynomials: int = 40
    energy_limit_mev: float = 300.0
    energy_step_mev: float = 0.5
    default_width_mev: float = 60.0
    smoothness_range: tuple[float, float] = (1e6, 1.0)
    smoothness_steps: int = 37


class EncoderConfig(_Settings):
    stage_channels: tuple[int, ...] = (16, 32, 64, 128)
    blocks_per_stage: int = 1
    output_channels: int = 32
    feature_count: int = 256


class FlowConfig(_Settings):
    blocks: int = 6
    hidden_units: int = 128
    spline_segments: int = 16
    spline_bound: float = 5.0
    noise_level_frequencies: int = 6
    noise_draws_per_map: int = 16
    max_noise_level: float = 0.3
    readout_noise_level: float = 0.05


class TrainingConfig(_Settings):
    steps: int = 10_000
    batch_size: int = 512
    learning_rate: float = 1e-3
    warmup_fraction: float = 0.05
    weight_decay: float = 0.05
    max_gradient_norm: float = 1.0
    validations: int = 20
    seed: int = 0


class Config(_Settings):
    name: str
    head: Literal["nfm", "classifier"] = "nfm"
    train_maps: SimulationConfig = SimulationConfig()
    validation_maps: SimulationConfig = SimulationConfig(count=12_000, seed=0)
    encoder: EncoderConfig = EncoderConfig()
    flow: FlowConfig = FlowConfig()
    training: TrainingConfig = TrainingConfig()
