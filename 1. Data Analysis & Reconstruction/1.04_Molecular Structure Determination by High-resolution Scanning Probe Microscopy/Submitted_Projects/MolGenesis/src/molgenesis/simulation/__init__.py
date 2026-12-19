from typing import TYPE_CHECKING

from ._env import configure_runtime_env

configure_runtime_env()

if TYPE_CHECKING:
    from .config import SimulationConfig
    from .molecule import AdsorbedMolecule, build_adsorbed_molecule
    from .pipeline import SimulationResult, run_batch_generation, simulate_molecule

__all__ = [
    "SimulationConfig",
    "AdsorbedMolecule",
    "SimulationResult",
    "build_adsorbed_molecule",
    "simulate_molecule",
    "run_batch_generation",
]


def __getattr__(name: str) -> object:
    if name == "SimulationConfig":
        from .config import SimulationConfig

        return SimulationConfig
    if name in {"AdsorbedMolecule", "build_adsorbed_molecule"}:
        from .molecule import AdsorbedMolecule, build_adsorbed_molecule

        return {
            "AdsorbedMolecule": AdsorbedMolecule,
            "build_adsorbed_molecule": build_adsorbed_molecule,
        }[name]
    if name in {"SimulationResult", "simulate_molecule", "run_batch_generation"}:
        from .pipeline import SimulationResult, run_batch_generation, simulate_molecule

        return {
            "SimulationResult": SimulationResult,
            "simulate_molecule": simulate_molecule,
            "run_batch_generation": run_batch_generation,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
