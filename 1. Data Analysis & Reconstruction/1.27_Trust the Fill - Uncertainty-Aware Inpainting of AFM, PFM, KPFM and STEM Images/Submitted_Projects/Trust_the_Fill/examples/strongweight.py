"""Classical DLBlend member with a visible-only mixture and a STEM specialist."""

import json
from pathlib import Path

from examples import selfweight
from trustfill.adapters import resolve
from trustfill.api import Input, Prediction, Reconstructor

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "strongweight.json"


def build() -> Reconstructor:
    """Use harmonic, biharmonic and nonlocal means, adding Fourier for STEM."""
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    common = config["common"]
    predictors = {}
    for stem, panel in ((False, common), (True, common | config["stem_only"])):
        members = {
            name: (resolve(method["predict"]), method["params"])
            for name, method in sorted(panel.items())
        }
        predictors[stem] = selfweight.build(members, config["checks"], config["ridge"])

    def predict(x: Input) -> Prediction:
        return predictors[x.dataset == "stem"](x)

    return predict
