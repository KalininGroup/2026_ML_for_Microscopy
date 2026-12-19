import pathlib, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from prior import prior_quantiles

def run(scope, line1: str, budget_s: float):
    yield scope.t, prior_quantiles(line1)
