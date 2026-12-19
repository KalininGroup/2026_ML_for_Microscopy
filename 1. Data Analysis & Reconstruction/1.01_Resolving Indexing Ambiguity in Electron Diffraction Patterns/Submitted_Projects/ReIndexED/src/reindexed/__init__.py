"""ReIndexED: resolve pseudo-symmetric indexing ambiguity in serial electron
diffraction from intensities, using only the unit-cell metric.

Pipeline (one module per layer):

    quality -> index -> signal -> ambiguity -> merge -> validity -> agent -> cli
                 ^                   ^
          config (cell metric)   pseudosym (operator T)
"""

__version__ = "0.1.0"
