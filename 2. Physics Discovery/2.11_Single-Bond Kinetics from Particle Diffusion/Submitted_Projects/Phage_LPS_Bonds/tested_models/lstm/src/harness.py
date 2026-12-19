"""Harness de evaluación con el `score.py` oficial y umbrales a superar (estilo TDD).

Cada chequeo corre un pipeline (por su fábrica) sobre películas etiquetadas en modo
ciego, escribe la salida con el formato de la entrega y la puntúa con las funciones
del `score.py` oficial:

- bonds:     LOOV sobre las 3 películas de examples_bonds (share exact y MAE).
- params:    LOOV sobre las 3 películas de examples_kinetics (error medio |log10|).
- n_binders: N inferido vs N real de la condición en las 75 películas de data.

Un chequeo pasa si iguala o mejora el umbral de `Targets` (el mejor resultado medido
hasta ahora). El pipeline dummy los falla todos: es el punto de partida en rojo.
"""

from __future__ import annotations

import importlib.util
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import numpy as np
import pandas as pd

from .data import PARAM_NAMES, ROOT, DataRepository, Movie
from .pipelines import PipelineFactory

OUT = ROOT / "outputs" / "src"
CheckName = Literal["bonds", "params", "n_binders"]
ALL_CHECKS: tuple[CheckName, ...] = ("bonds", "params", "n_binders")


@dataclass(frozen=True)
class Targets:
    """Umbrales = mejor resultado medido (fuente entre paréntesis)."""

    bonds_share_exact: float = 0.481  # v0 HMM, score.py sobre examples_bonds
    bonds_mae: float = 0.596  # v0 HMM, ídem
    kon: float = 0.1406  # v1 HMM, LOO estricto sobre examples_kinetics
    koff: float = 0.3423  # ídem
    kdig: float = 0.5101  # ídem
    D_anchor: float = 0.046  # ídem
    n_binders: float = 0.973  # v1, acierto de N en data


@dataclass(frozen=True)
class Check:
    name: str
    value: float
    target: float
    higher_is_better: bool

    @property
    def passed(self) -> bool:
        if not np.isfinite(self.value):
            return False
        if self.higher_is_better:
            return self.value >= self.target
        return self.value <= self.target


def load_score(path: Path) -> ModuleType:
    """Importa el score.py oficial como módulo (sin copiarlo ni modificarlo)."""
    spec = importlib.util.spec_from_file_location("score", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"no se pudo cargar {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Harness:
    """Evalúa un pipeline contra examples y data con el score.py oficial."""

    def __init__(
        self,
        factory: PipelineFactory,
        name: str,
        repo: DataRepository | None = None,
        out_dir: Path | None = None,
        targets: Targets | None = None,
    ) -> None:
        self.factory = factory
        self.repo = repo or DataRepository()
        self.out_dir = out_dir or OUT / "eval" / name
        self.targets = targets or Targets()
        self.score: Any = load_score(self.repo.score_path)

    def _examples(self) -> tuple[list[Movie], list[Movie]]:
        return (
            list(self.repo.movies("examples_bonds")),
            list(self.repo.movies("examples_kinetics")),
        )

    def bonds(self) -> list[Check]:
        """LOOV: ajusta con 2 películas de bonds, predice la tercera a ciegas."""
        bond_movies, kin_movies = self._examples()
        sub_dir = self.out_dir / "bonds"
        shutil.rmtree(sub_dir, ignore_errors=True)  # nada de archivos de otra corrida
        sub_dir.mkdir(parents=True)
        for i, held in enumerate(bond_movies):
            pipe = self.factory()
            pipe.fit([m for j, m in enumerate(bond_movies) if j != i], kin_movies)
            _, bonds = pipe.predict_bonds(held.blind())
            bonds.select("track_id", "frame", "bonds").write_csv(
                sub_dir / f"{held.movie_id}.csv"
            )
        per = self.score.score_bonds(self.repo.tracks_dir("examples_bonds"), sub_dir)
        w = per["answered"].clip(lower=0)
        # Mismo agregado que imprime score.py: lo no respondido cuenta como error.
        share = float((per["share_exact"].fillna(0) * w).sum() / per["positions"].sum())
        mae = (
            float(np.average(per["mean_abs_err"].fillna(0), weights=w))
            if w.sum()
            else float("nan")
        )
        t = self.targets
        return [
            Check("bonds share_exact", share, t.bonds_share_exact, True),
            Check("bonds mae", mae, t.bonds_mae, False),
        ]

    def params(self) -> list[Check]:
        """LOOV: ajusta con 2 películas de cinética, estima la tercera a ciegas."""
        bond_movies, kin_movies = self._examples()
        rows = []
        for i, held in enumerate(kin_movies):
            pipe = self.factory()
            pipe.fit(bond_movies, [m for j, m in enumerate(kin_movies) if j != i])
            res = pipe.run(held.blind())
            rows.append({"movie_id": res.movie_id, **res.params.as_dict()})
        sub = pd.DataFrame(rows)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        sub.to_csv(self.out_dir / "params_examples_kinetics.csv", index=False)
        answers = pd.read_csv(self.repo.root / "examples_kinetics" / "kinetics.csv")
        res_all = self.score.score_params(answers, sub).iloc[0]
        print(res_all.to_string())
        return [
            Check(
                f"{k} log10_err",
                float(res_all.get(f"{k}_mean_abs_log10_err", np.nan)),
                getattr(self.targets, k),
                False,
            )
            for k in PARAM_NAMES
        ]

    def n_binders(self, limit: int | None = None) -> list[Check]:
        """Acierto de N en data (condición conocida), prediciendo a ciegas."""
        bond_movies, kin_movies = self._examples()
        pipe = self.factory()
        pipe.fit(bond_movies, kin_movies)
        hits = []
        for movie in self.repo.movies("data", limit):
            assert movie.meta.condition is not None
            pred = pipe.multivalency.predict(movie.blind())
            hits.append(pred == movie.meta.condition.max_multivalency)
        return [
            Check(
                "n_binders share_exact",
                float(np.mean(hits)),
                self.targets.n_binders,
                True,
            )
        ]

    def run(self, checks: Sequence[CheckName] = ALL_CHECKS) -> list[Check]:
        out: list[Check] = []
        for name in checks:
            print(f"\n== {name}")
            out += getattr(self, name)()
        return out


def report(checks: Sequence[Check]) -> bool:
    """Imprime la tabla de chequeos; devuelve True si pasan todos."""
    print(f"\n{'chequeo':24s} {'valor':>8s} {'umbral':>8s}  estado")
    for c in checks:
        sign = ">=" if c.higher_is_better else "<="
        state = "PASA" if c.passed else "FALLA"
        print(f"{c.name:24s} {c.value:8.4f} {sign}{c.target:7.4f}  {state}")
    ok = all(c.passed for c in checks)
    print(f"\n{sum(c.passed for c in checks)}/{len(checks)} chequeos pasan")
    return ok
