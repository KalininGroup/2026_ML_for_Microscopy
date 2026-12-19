# Nb₃Sn superconducting-wire microscopy dataset

This dataset includes a 60 µm SE/AFM/EDS field, a nested 20 µm AFM topography/phase field, and a separate 700 µm SE/EDS overview. Elemental maps are provided as stored float32 TIFFs with JSON sidecars. The two `.fsexp` files in `native_experiment/` preserve the complete saved experiments as optional companions.

The 60 µm AFM region is saved with a correlated flag and shares nominal coordinates with the SE/EDS field; the overview comes from a separate experiment. Treat cross-modal alignment as nominal unless independently validated. EDS maps show recorded element-map intensity, not calibrated concentration.

This is a microscopy dataset only. No critical-current-versus-field curves, transport-current measurements, or other superconducting performance tables are included.
