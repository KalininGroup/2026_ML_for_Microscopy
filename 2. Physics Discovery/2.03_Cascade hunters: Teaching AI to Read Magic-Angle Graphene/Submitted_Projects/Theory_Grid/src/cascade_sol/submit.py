import csv
from pathlib import Path

import cascade_hunters as ch
import tyro
from cascade_hunters.score import report, score

from cascade_sol.data.official import load_split
from cascade_sol.models.cascade_model import CascadeModel
from cascade_sol.posterior import cascade_probabilities, load_model
from cascade_sol.scoring import ANSWER_COLUMNS, to_answers


def submit(run: Path, output: Path) -> None:
    model = load_model(run)
    dev_answers = _answer_split(model, "dev")
    print(report(score(dev_answers, ch.dev_answers())))
    _write_csv(_answer_split(model, "test"), output)


def _answer_split(model: CascadeModel, split: str) -> dict[str, dict[str, float]]:
    names, maps = load_split(split)
    answers = to_answers(cascade_probabilities(model, maps))
    return dict(zip(names, answers, strict=True))


def _write_csv(answers: dict[str, dict[str, float]], output: Path) -> None:
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, ["id", *ANSWER_COLUMNS])
        writer.writeheader()
        for name, answer in answers.items():
            writer.writerow({"id": name, **answer})


if __name__ == "__main__":
    tyro.cli(submit)
