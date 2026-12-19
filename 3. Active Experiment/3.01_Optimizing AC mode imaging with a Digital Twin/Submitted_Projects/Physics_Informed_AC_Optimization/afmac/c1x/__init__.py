"""Challenge 1, extended: force-limited imaging with three selectable algorithms.

    A  the original deterministic search (``afmac.challenges.best_image_under_force``),
       called unchanged;
    B  an improved deterministic search: small, trend-aware steps, a hard force ledger,
       a measured gain ceiling, early stopping;
    C  constrained Bayesian optimisation: Gaussian-process models of peak force and of an
       observable image-quality loss, a conservative force bound, a trust region around
       verified settings, and algorithm B as the fallback.

Nothing in this package reads Truth, sample settings or the tip's parameters. Ground truth
is only used by the offline evaluation scripts in ``scripts/``.
"""
