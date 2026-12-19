"""Carbide segmenter, cached probability maps and the training queue for the entry.

Entry points (run from the repository root):

    python -m ours.train   --fold outer_<specimen>|inner_<specimen> --seed 0
    python -m ours.predict --fold outer_<specimen>|inner_<specimen> --seed 0
    python -m ours.queue   --stages outer0 inner0 outer12

The U-Net training code is adapted from pipeline/bakeoff/train_unet.py of
github.com/neal4146/nanowire-segmentation (code only; no images, labels or
weights from that project are used here).
"""
