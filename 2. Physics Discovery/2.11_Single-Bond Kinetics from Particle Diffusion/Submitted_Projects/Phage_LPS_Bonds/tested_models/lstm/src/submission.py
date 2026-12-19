"""Arma la entrega final con la estructura del README del dataset.

    <out>/params_data.csv   plantilla de data + n_binders, una fila por película
    <out>/params_test.csv   ídem para test
    <out>/bonds/<id>.csv    track_id, frame, bonds: todas las filas del track

En data se usa la condición conocida (el README lo permite); test no la trae.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from .data import PARAM_NAMES, DataRepository, SubmitSplit
from .pipelines import PipelineFactory


def write_submission(
    factory: PipelineFactory,
    out_dir: Path,
    repo: DataRepository | None = None,
    splits: Sequence[SubmitSplit] = ("data", "test"),
    limit: int | None = None,
) -> Path:
    """Ajusta con todos los examples y escribe bonds y params de cada split.

    `limit` procesa solo las primeras películas de cada split (prueba rápida); en ese
    caso los params quedan incompletos y no se exige cubrir la plantilla.
    """
    repo = repo or DataRepository()
    pipe = factory()
    pipe.fit(
        list(repo.movies("examples_bonds")), list(repo.movies("examples_kinetics"))
    )
    bonds_dir = out_dir / "bonds"
    bonds_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        rows = []
        for movie in repo.movies(split, limit):
            res = pipe.run(movie)  # run() valida bonds contra los tracks
            res.bonds.select("track_id", "frame", "bonds").write_csv(
                bonds_dir / f"{res.movie_id}.csv"
            )
            rows.append(
                {
                    "movie_id": res.movie_id,
                    **res.params.as_dict(),
                    "n_binders": res.n_binders,
                }
            )
            print(f"{split} {res.movie_id}: N={res.n_binders}")
        params = (
            repo.template(split)
            .select("movie_id")
            .join(pl.DataFrame(rows), on="movie_id", how="left", maintain_order="left")
        )
        missing = params.filter(pl.col(PARAM_NAMES[0]).is_null()).height
        if missing and limit is None:
            raise ValueError(f"{split}: {missing} películas de la plantilla sin params")
        params.write_csv(out_dir / f"params_{split}.csv")
    return out_dir
