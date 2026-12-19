"""Segmentation model: label every pixel of an SEM image (moving finger, anchor, ...) with a fine-tuned SAM.

Making training data (normal `uv` environment):
    geometry.py   structure outlines in micrometres -> class masks; overlay() to check them by eye
    crops.py      random view + blur + noise of a clean image, with the exactly matching mask

Using the model (`microsam` conda environment):
    predict.py    START HERE: run a trained model on your own images
    train.py      fine-tune Meta's original SAM ViT-B
    evaluate.py   score a trained model on seeds it has not seen

Guide: segmentation/README.md. Full history and results: docs/SAM_LOG.md.
"""
