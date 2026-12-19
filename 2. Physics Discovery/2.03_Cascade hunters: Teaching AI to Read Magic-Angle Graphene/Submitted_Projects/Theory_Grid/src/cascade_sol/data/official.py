import cascade_hunters as ch
import numpy as np

from cascade_sol.data.canonical import canonical_pseudo_experiment


def load_split(split: str) -> tuple[list[str], np.ndarray]:
    names = ch.pseudo_ids(split)
    maps = [canonical_pseudo_experiment(ch.load_pseudo(name, split)) for name in names]
    return names, np.stack(maps)
