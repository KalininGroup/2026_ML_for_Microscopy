"""Registro de pipelines por nombre: cada versión nueva (v2_hmm, LSTM...) se agrega aquí.

Se registra una fábrica (no una instancia) porque el harness crea un pipeline nuevo
por fold de LOOV, para que ningún estado ajustado pase de un fold a otro.

    @register("v2_hmm")
    def v2_hmm() -> Pipeline:
        return Pipeline("v2_hmm", MiMultivalency(), MiBonds(), MiKinetics())
"""

from __future__ import annotations

from collections.abc import Callable

from .dummy import ConstantBonds, ConstantKinetics, ConstantMultivalency
from .interfaces import Pipeline

PipelineFactory = Callable[[], Pipeline]
REGISTRY: dict[str, PipelineFactory] = {}


def register(name: str) -> Callable[[PipelineFactory], PipelineFactory]:
    def deco(factory: PipelineFactory) -> PipelineFactory:
        if name in REGISTRY:
            raise ValueError(f"pipeline ya registrado: {name}")
        REGISTRY[name] = factory
        return factory

    return deco


def get(name: str) -> PipelineFactory:
    if name not in REGISTRY:
        raise KeyError(f"pipeline desconocido: {name}; hay {sorted(REGISTRY)}")
    return REGISTRY[name]


@register("dummy")
def dummy() -> Pipeline:
    """Constantes: formato válido, puntaje malo. Debe fallar la evaluación."""
    return Pipeline(
        "dummy", ConstantMultivalency(), ConstantBonds(), ConstantKinetics()
    )
