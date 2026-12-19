import pathlib, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from prior import prior_quantiles

def run(scope, line1: str, budget_s: float):
    q = prior_quantiles(line1)
    yield scope.t, q
    scope.set('mag', 2e4)
    scope.set('c2', 21.2)
    scope.set('obj.focus', -1e-6)
    idx = 0
    while scope.t < budget_s:
        x = ((idx % 7) - 3) * 1e-6
        y = (((idx // 7) % 7) - 3) * 1e-6
        scope.move_to(x, y)
        scope.acquire(0.1)
        idx += 1
        yield scope.t, q
