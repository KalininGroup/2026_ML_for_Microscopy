"""Reconstruction of masked (blanked) scan lines, line by line.

Approach (exactly as in the scanning workflow):

1. the network predicts the first blanked line,
2. note which line it is,
3. overwrite that line in the image with the prediction,
4. predict the next blanked line from the updated image, repeat.

Because the architecture is one causal convolution followed by ``1x1`` layers,
the prediction of line ``i`` depends only on the last ``kernel_height`` input
rows. Each line can therefore be predicted from a small crop of the current
image instead of the whole image -- numerically identical, but much faster.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def blank_rows_for_image(height: int, start: int = 1, step: int = 2) -> np.ndarray:
    """Row indices of the blanked lines for ``height`` scan lines."""
    return np.arange(start, height, step)


def _kernel_reach(model: tf.keras.Model) -> int:
    """Number of input rows an output pixel depends on (the first layer's
    kernel height)."""
    for layer in model.layers:
        ks = getattr(layer, "kernel_size", None)
        if ks is not None:
            return int(ks[0] if isinstance(ks, (tuple, list)) else ks)
    return 5


def predict_mc(
    model: tf.keras.Model, x: np.ndarray, n_passes: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Monte-Carlo dropout prediction: ``n_passes`` stochastic forward passes.

    Returns ``(mean, std)``, both ``(H, W, C)``. The mean is the prediction and
    the pixel-wise standard deviation across passes is the per-pixel confidence
    (smaller ``std`` = more confident). Only meaningful if the model was trained
    with dropout layers.
    """
    call = tf.function(lambda t: model(t, training=True))
    outs = np.stack(
        [call(tf.constant(x)[None]).numpy()[0] for _ in range(n_passes)]
    )
    return outs.mean(axis=0), outs.std(axis=0)


def reconstruct_blanked_lines(
    model: tf.keras.Model,
    masked: np.ndarray,
    blank_rows: np.ndarray | None = None,
    kernel_reach: int | None = None,
) -> np.ndarray:
    """Reconstruct the blanked lines of ``masked`` one line at a time.

    For every blanked row, in top-to-bottom order:

    * the network predicts the line from the current image (rows above it,
      including the already reconstructed blanked lines),
    * the line is overwritten in the image with the prediction,
    * the next blanked line is predicted from this updated image.

    So kernels that span several lines always see the network's own
    reconstructions of the blanked lines above -- never the zeros of a
    still-blanked line.

    Parameters
    ----------
    model:
        A causal (raster-scan) blind-spot predictor.
    masked:
        ``(H, W, C)`` image with some rows blanked (set to zero).
    blank_rows:
        Indices of the blanked rows. Defaults to every second row
        (``1, 3, 5, ...``).
    kernel_reach:
        Number of input rows the output depends on. Auto-detected from the
        first layer's kernel size when not given.

    Returns
    -------
    reconstructed:
        ``(H, W, C)`` image where the blanked rows have been replaced by the
        network's predictions and all other rows are unchanged.
    """
    masked = np.asarray(masked, dtype=np.float32)
    if blank_rows is None:
        blank_rows = blank_rows_for_image(masked.shape[0])
    if kernel_reach is None:
        kernel_reach = _kernel_reach(model)

    img = masked.copy()
    call = tf.function(lambda x: model(x, training=False))
    for row in blank_rows:
        # Feed only the last `kernel_reach` rows (including the current one);
        # output row `row` depends on nothing above that.
        start = max(0, row - kernel_reach + 1)
        crop = img[start : row + 1]
        if crop.shape[0] < kernel_reach:
            pad = kernel_reach - crop.shape[0]
            crop = np.concatenate(
                [np.zeros((pad,) + crop.shape[1:], dtype=np.float32), crop],
                axis=0,
            )
        output = call(tf.constant(crop)[None]).numpy()[0]
        # Clip to the training distribution so out-of-range predictions are not
        # fed back into the network on later lines.
        img[row] = np.clip(output[-1], 0.0, 1.0)  # overwrite the predicted line
    return img


def reconstruct_with_uncertainty(
    model: tf.keras.Model,
    masked: np.ndarray,
    blank_rows: np.ndarray | None = None,
    kernel_reach: int | None = None,
    n_passes: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Line-by-line reconstruction with Monte-Carlo dropout uncertainty.

    Same algorithm as :func:`reconstruct_blanked_lines`, but every predicted
    line is the mean of ``n_passes`` stochastic forward passes (dropout
    active), and the pixel-wise standard deviation across those passes is
    returned as a per-pixel confidence map.

    Returns
    -------
    reconstructed:
        ``(H, W, C)`` image with the blanked rows replaced by the mean
        predictions.
    uncertainty:
        ``(H, W, C)`` map: the standard deviation of the predicted pixels
        (zero on the non-blanked rows).
    """
    masked = np.asarray(masked, dtype=np.float32)
    if blank_rows is None:
        blank_rows = blank_rows_for_image(masked.shape[0])
    if kernel_reach is None:
        kernel_reach = _kernel_reach(model)

    img = masked.copy()
    uncertainty = np.zeros_like(masked)
    call = tf.function(lambda x: model(x, training=True))
    for row in blank_rows:
        start = max(0, row - kernel_reach + 1)
        crop = img[start : row + 1]
        if crop.shape[0] < kernel_reach:
            pad = kernel_reach - crop.shape[0]
            crop = np.concatenate(
                [np.zeros((pad,) + crop.shape[1:], dtype=np.float32), crop],
                axis=0,
            )
        outs = np.stack(
            [call(tf.constant(crop)[None]).numpy()[0][-1] for _ in range(n_passes)]
        )
        mean_line = outs.mean(axis=0)
        img[row] = np.clip(mean_line, 0.0, 1.0)
        uncertainty[row] = outs.std(axis=0)
    return img, uncertainty
