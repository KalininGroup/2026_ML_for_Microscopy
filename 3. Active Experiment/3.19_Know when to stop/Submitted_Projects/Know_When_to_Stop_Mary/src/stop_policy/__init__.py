"""Know-when-to-stop extension for the michack3 reliable-SEM starter.

Pipeline (each step is a module):
    config    every fixed setting, chosen before the final test run
    data      normalisation, random crops, augmentation
    model     U-Net with GroupNorm, loss, model file names, loading
    train     training one ensemble member, load-or-train per fold
    predict   ensemble predictions and per-image records (test and inner)
    policy    the decision rule: bse_low -> se_low -> accept / abstain, plus controls
    evaluate  tables, correlations, CSV output, plots
    diagnose  mask metrics and visual error analysis

The starter package ``reliable_sem`` is used unchanged (Dataset, Replay, summarize).
Torch is imported only by the modules that need it, so ``config`` and the
pure decision rule in ``policy`` work without torch.
"""

__version__ = "0.1.0"
