"""Blind-spot convolution: standard convolutions whose kernels have user-specified
spatial taps permanently weighted at zero.

A *blind spot* kernel is a convolutional kernel with one or more of its spatial
positions forced to zero.  The classic example is a predictive (autoregressive)
model, e.g. PixelCNN or blind-spot denoising networks, where the centre tap of a
``3x3`` kernel is masked so that the output pixel cannot "see" the input pixel at
the same location.  This module lets the caller choose *which* taps are blind,
either by a string shortcut (``"center"``, ``"none"``), an explicit position, a
list of positions, or an arbitrary boolean mask.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# ``tensorflow.keras.saving`` only exists in Keras 3 (TF >= 2.16); Keras 2
# (TF < 2.16) keeps the same helper under ``tensorflow.keras.utils``.
try:  # Keras 3 (TF >= 2.16)
    from tensorflow.keras.saving import register_keras_serializable
except ImportError:  # Keras 2 (TF < 2.16)
    from tensorflow.keras.utils import register_keras_serializable

__all__ = [
    "build_blind_spot_mask",
    "build_causal_mask",
    "build_line_causal_mask",
    "build_blind_spot_kernel",
    "BlindSpotConv2D",
]


def build_causal_mask(kernel_size: int | tuple[int, int]) -> np.ndarray:
    """Return the *causal raster-scan* mask for a ``(kh, kw)`` kernel.

    This is the mask for scanning-probe data, where the probe has already
    covered every row above the current one and, within the current row, every
    pixel left of the probe. The kernel may therefore use taps above the centre
    and taps to the left of the centre, but never the centre pixel itself, the
    pixels to its right, or any pixel below it::

        kh=3, kw=5                      kh=5, kw=5
        [[0, 0, 0, 0, 0],               [[0, 0, 0, 0, 0],
         [0, 0, 1, 1, 1],                [0, 0, 0, 0, 0],
         [1, 1, 1, 1, 1]]               [0, 0, 1, 1, 1],
                                         [1, 1, 1, 1, 1],
                                         [1, 1, 1, 1, 1]]

    ``1`` marks the masked (forbidden) taps. Rows are scan lines; within a row
    the probe moves left to right.
    """
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    kh, kw = kernel_size
    if kh % 2 != 1 or kw % 2 != 1:
        raise ValueError(
            f"A causal mask requires an odd kernel size, got {kernel_size}."
        )
    ch = kh // 2
    mask = np.zeros((kh, kw), dtype=bool)
    mask[ch, kw // 2 :] = True  # centre tap and everything right of it
    mask[ch + 1 :, :] = True  # every tap below the centre row
    return mask


def build_line_causal_mask(kernel_size: int | tuple[int, int]) -> np.ndarray:
    """Return the *line-causal* mask: only taps strictly above the centre row
    are allowed.

    This is the mask for predicting one whole scan line at a time. When the
    line being predicted is still blank, the pixels to the left of the analysed
    pixel have not been corrected yet either, so the entire centre row must be
    masked -- the kernel may only use the already-completed lines above::

        kh=3, kw=5                      kh=5, kw=5
        [[0, 0, 0, 0, 0],               [[0, 0, 0, 0, 0],
         [1, 1, 1, 1, 1],                [0, 0, 0, 0, 0],
         [1, 1, 1, 1, 1]]               [1, 1, 1, 1, 1],
                                         [1, 1, 1, 1, 1],
                                         [1, 1, 1, 1, 1]]

    ``1`` marks the masked (forbidden) taps. This mask keeps training and
    inference consistent for whole-line prediction: the network never learns to
    rely on same-line pixels that are unavailable at prediction time.
    """
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    kh, kw = kernel_size
    if kh % 2 != 1 or kw % 2 != 1:
        raise ValueError(
            f"A line-causal mask requires an odd kernel size, got {kernel_size}."
        )
    mask = np.zeros((kh, kw), dtype=bool)
    mask[kh // 2 :, :] = True  # the centre row and everything below it
    return mask


def build_blind_spot_mask(
    kernel_size: int | tuple[int, int],
    blind_spot: str | tuple[int, int] | list[tuple[int, int]] | np.ndarray = "center",
) -> np.ndarray:
    """Return a boolean ``(kh, kw)`` mask where ``True`` marks the taps that are
    forced to zero (the blind spots).

    Parameters
    ----------
    kernel_size:
        Either an integer (square kernel) or a ``(kh, kw)`` tuple.
    blind_spot:
        Which taps of the kernel are blind (weighted at zero):

        * ``"center"`` -- the centre tap of an odd-sized square kernel. This is
          the classic blind-spot kernel used for predictive / self-supervised
          denoising models.
        * ``"causal"`` (alias ``"raster"``) -- the full causal raster-scan mask:
          only taps above the centre row and left of the centre tap are allowed.
          This is the mask for scanning-probe data, where the probe has already
          covered the rows above and the left part of the current row. See
          :func:`build_causal_mask`.
        * ``"line"`` (alias ``"above"``) -- the line-causal mask: only taps
          strictly above the centre row are allowed, the whole centre row is
          masked. Use this when one whole scan line is predicted at a time from
          the completed lines above. See :func:`build_line_causal_mask`.
        * ``"none"`` -- no tap is blind (an ordinary kernel).
        * a single ``(row, col)`` position, e.g. ``(0, 0)`` to blind the top-left
          corner.
        * an iterable of ``(row, col)`` positions, e.g. ``[(1, 1), (0, 2)]``.
        * a boolean ``(kh, kw)`` array; ``True`` entries are blind.

    Returns
    -------
    mask:
        Boolean array of shape ``(kh, kw)``.
    """
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    kh, kw = kernel_size

    arr = np.asarray(blind_spot)
    if arr.dtype == bool and arr.shape == (kh, kw):
        return arr
    if isinstance(blind_spot, str):
        if blind_spot == "center":
            if kh % 2 != 1 or kw % 2 != 1:
                raise ValueError(
                    "'center' blind spot requires an odd kernel size, got "
                    f"{kernel_size}."
                )
            positions = [(kh // 2, kw // 2)]
        elif blind_spot in ("causal", "raster"):
            return build_causal_mask(kernel_size)
        elif blind_spot in ("line", "above"):
            return build_line_causal_mask(kernel_size)
        elif blind_spot == "none":
            positions = []
        else:
            raise ValueError(
                f"Unknown blind_spot string {blind_spot!r}; expected "
                f"'center', 'causal', 'line' or 'none'."
            )
    elif isinstance(blind_spot, np.ndarray) and blind_spot.dtype == bool:
        if blind_spot.shape != (kh, kw):
            raise ValueError(
                f"Boolean mask of shape {blind_spot.shape} does not match "
                f"kernel size {kernel_size}."
            )
        return np.asarray(blind_spot)
    elif (
        isinstance(blind_spot, (tuple, list))
        and len(blind_spot) == 2
        and all(isinstance(v, (int, np.integer)) for v in blind_spot)
    ):
        positions = [tuple(blind_spot)]  # a single (row, col) position
    else:
        positions = [tuple(p) for p in blind_spot]

    mask = np.zeros((kh, kw), dtype=bool)
    for i, j in positions:
        if not (0 <= i < kh and 0 <= j < kw):
            raise ValueError(
                f"Blind spot position {(i, j)} is outside the kernel of size "
                f"{kernel_size}."
            )
        mask[i, j] = True
    return mask


def build_blind_spot_kernel(
    kernel_size: int | tuple[int, int],
    in_channels: int,
    out_channels: int,
    blind_spot: str | tuple[int, int] | list[tuple[int, int]] | np.ndarray = "center",
    seed: int | None = None,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Build a blind-spot convolution kernel with the requested taps pinned to zero.

    The non-blind taps are initialised with a He-like normal scheme whose scale
    is computed from the *effective* fan-in, i.e. only the taps that are actually
    active, so that the output variance is comparable to that of an ordinary
    kernel with the same number of active weights.

    Parameters
    ----------
    kernel_size:
        Either an integer (square kernel) or a ``(kh, kw)`` tuple.
    in_channels:
        Number of input channels.
    out_channels:
        Number of output channels.
    blind_spot:
        Which taps of the kernel are weighted at zero. See
        :func:`build_blind_spot_mask` for the accepted forms.
    seed:
        Random seed for reproducible kernels.
    dtype:
        Floating dtype of the returned kernel.

    Returns
    -------
    kernel:
        Float array of shape ``(kh, kw, in_channels, out_channels)`` with zeros
        at every blind tap (all channels of that tap are zero).
    """
    mask = build_blind_spot_mask(kernel_size, blind_spot)
    kh, kw = mask.shape
    n_active = int(mask.size - mask.sum())
    if n_active == 0:
        raise ValueError("All taps of the kernel are blind; nothing to convolve.")

    rng = np.random.default_rng(seed)
    fan_in = n_active * in_channels
    stddev = np.sqrt(2.0 / fan_in)  # He normal, scaled to the active taps only
    kernel = rng.normal(0.0, stddev, size=(kh, kw, in_channels, out_channels))
    kernel = kernel.astype(dtype)
    kernel *= (~mask)[:, :, None, None]  # zero every blind tap, all channels
    return kernel


@register_keras_serializable(package="blind_spot_inpainting")
class BlindSpotConv2D(layers.Conv2D):
    """A ``Conv2D`` whose kernel keeps user-specified taps permanently at zero.

    The masked taps are re-zeroed on every forward pass, which also makes their
    gradients identically zero, so the blind spots stay exactly zero during
    training and the layer cannot learn through them.

    Examples
    --------
    >>> layer = BlindSpotConv2D(filters=32, kernel_size=3, blind_spot="center",
    ...                         padding="same", activation="relu")
    >>> layer.build((None, 64, 64, 3))
    >>> tf.reduce_all(layer.kernel[1, 1, ...] == 0.0).numpy()
    True
    """

    def __init__(
        self,
        filters: int,
        kernel_size: int | tuple[int, int],
        blind_spot: str | tuple[int, int] | list[tuple[int, int]] | np.ndarray = "center",
        strides: int | tuple[int, int] = 1,
        padding: str = "same",
        data_format: str | None = None,
        dilation_rate: int | tuple[int, int] = 1,
        groups: int = 1,
        activation: str | None = None,
        use_bias: bool = True,
        kernel_initializer: str = "glorot_uniform",
        bias_initializer: str = "zeros",
        kernel_regularizer=None,
        bias_regularizer=None,
        activity_regularizer=None,
        kernel_constraint=None,
        bias_constraint=None,
        **kwargs,
    ):
        self.blind_spot = blind_spot
        self._blind_mask: tf.Tensor | None = None
        super().__init__(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding=padding,
            data_format=data_format,
            dilation_rate=dilation_rate,
            groups=groups,
            activation=activation,
            use_bias=use_bias,
            kernel_initializer=kernel_initializer,
            bias_initializer=bias_initializer,
            kernel_regularizer=kernel_regularizer,
            bias_regularizer=bias_regularizer,
            activity_regularizer=activity_regularizer,
            kernel_constraint=kernel_constraint,
            bias_constraint=bias_constraint,
            **kwargs,
        )

    def get_config(self) -> dict:
        config = super().get_config()
        config["blind_spot"] = self.blind_spot
        return config

    def build(self, input_shape) -> None:
        super().build(input_shape)
        kh, kw = tuple(self.kernel_size)
        mask = build_blind_spot_mask((kh, kw), self.blind_spot)
        self._blind_mask = tf.constant(
            (~mask).astype("float32")[:, :, None, None]
        )  # (kh, kw, 1, 1), broadcast over all channels
        # Pin the blind taps to zero already at build time.
        self.kernel.assign(self.kernel * self._blind_mask)

    def call(self, inputs):
        if self._blind_mask is None:
            raise RuntimeError(
                "BlindSpotConv2D.call() invoked before build(); build the "
                "layer or the model first."
            )
        # Re-apply the mask on every forward pass so that the blind taps stay
        # exactly zero and their gradients are identically zero during training.
        masked_kernel = self.kernel * self._blind_mask
        convolution_op = getattr(self, "convolution_op", None)
        if convolution_op is None:
            convolution_op = self._convolution_op  # Keras < 3 naming
        outputs = convolution_op(inputs, masked_kernel)
        if self.use_bias:
            if self.data_format == "channels_last":
                bias_shape = (1, 1, 1, self.filters)
            else:
                bias_shape = (1, self.filters, 1, 1)
            outputs = tf.add(outputs, tf.reshape(self.bias, bias_shape))
        if self.activation is not None:
            outputs = self.activation(outputs)
        return outputs
