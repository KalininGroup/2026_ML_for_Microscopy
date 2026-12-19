"""Cascade Hunter: identify the generating cascade of a pseudo-experiment by inverting the public generator.

Modules: render (exact fast forward operator), objective (profiled misfits), gatemap (gate map by table search),
fit (one candidate), propose (shortlists), cnn (optional learned proposer), decide (calibrated probabilities and
near-mass decision), pipeline (Hunter), predict (submission CSV), bench (fresh-seed validation), checks (gates
G0-G3), explore (task 3 on real data). See SOLUTION.md at the repository root.
"""
from .pipeline import Hunter

__all__ = ["Hunter"]
