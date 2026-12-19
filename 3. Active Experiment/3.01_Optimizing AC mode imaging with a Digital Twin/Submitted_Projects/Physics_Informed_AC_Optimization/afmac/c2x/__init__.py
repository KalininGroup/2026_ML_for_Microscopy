"""Challenge 2 (stable repulsive imaging at the lowest force): improved algorithms B and C
next to the original ``afmac.challenges.lowest_force_repulsive`` (A), which is untouched.

Modules: features (repulsive-stability features, violation classes, coverage), surrogate
(toy repulsive model for offline tests), drive (tuning lines with features), algo_b
(physics-informed boundary search), algo_c (hybrid: B's coarse search + GP refinement),
guard (operator-style final-image guard), runner (one entry point for A, B, C).
"""
