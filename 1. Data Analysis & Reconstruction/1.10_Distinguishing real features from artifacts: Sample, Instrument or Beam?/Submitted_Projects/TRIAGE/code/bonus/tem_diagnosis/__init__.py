"""Inverse diagnosis of TEM image-series changes: sample, instrument or beam.

Modules (see reports/architecture_proposal.md):
  io        Module 1  ingestion: series, stage log, metadata, labels
  noise     Module 2  Poisson/Anscombe noise model, defect masking, soft masks
  align     Module 2  Unblur-style alignment, image-only and with the stage log as a prior
  spectra   Module 3  power spectra, Thon-ring fit, Fourier ring correlation

Provenance tags used in docstrings: [cisTEM] taken from Grant, Rohou & Grigorieff (2018) as published;
[adapted] a cisTEM idea changed for this problem; [new] not in cisTEM.
"""
