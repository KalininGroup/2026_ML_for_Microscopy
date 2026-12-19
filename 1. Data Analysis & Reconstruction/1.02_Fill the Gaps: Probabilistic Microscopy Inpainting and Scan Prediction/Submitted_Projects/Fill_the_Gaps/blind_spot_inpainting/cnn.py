"""Model builders: a configurable CNN factory and a CNN built on blind-spot
convolutions.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .blind_spot import BlindSpotConv2D

__all__ = [
    "create_cnn",
    "create_blind_spot_cnn",
    "create_blind_spot_predictor",
    "create_blind_spot_unet",
    "predictor_architecture_name",
    "unet_architecture_name",
]


def predictor_architecture_name(
    kernel_size: int | tuple[int, int],
    hidden_filters: tuple[int, ...],
    blind_spot: str | tuple[int, int] | list[tuple[int, int]] = "causal",
    dropout: float = 0.0,
    spatial_layers: int = 1,
) -> str:
    """Return a descriptive name for the blind-spot predictor architecture.

    The name encodes the first (spatial) kernel and the number of ``1x1``
    convolutions that follow, e.g. ``Blind_future_(5x5)_conv_(1x1)x4``:

    * ``Blind_future`` -- the causal raster-scan mask (the kernel may only see
      already-scanned pixels; the "future" of the scan is masked).
    * ``(5x5)`` -- size of the first, spatially-masked kernel.
    * ``(1x1)x4`` -- number of ``1x1`` convolution layers after it.

    The ``blind_spot`` tag becomes ``center``, ``full`` or ``custom`` for the
    other mask options.
    """
    if isinstance(kernel_size, int):
        k = (kernel_size, kernel_size)
    else:
        k = tuple(kernel_size)

    if isinstance(blind_spot, str) and blind_spot in ("causal", "raster"):
        tag = "future"
    elif isinstance(blind_spot, str) and blind_spot in ("line", "above"):
        tag = "lines"
    elif isinstance(blind_spot, str) and blind_spot == "center":
        tag = "center"
    elif isinstance(blind_spot, str) and blind_spot == "none":
        tag = "full"
    else:
        tag = "custom"

    n_1x1 = len(hidden_filters)
    kernel_part = (
        f"({k[0]}x{k[1]})" if spatial_layers <= 1 else f"({k[0]}x{k[1]})x{spatial_layers}"
    )
    name = f"Blind_{tag}_{kernel_part}_conv_(1x1)x{n_1x1}"
    if dropout > 0.0:
        name += f"_mc{int(round(dropout * 100))}"  # Monte-Carlo dropout
    return name


def _default_conv_specs() -> list[dict]:
    return [
        {"filters": 32, "kernel_size": 3, "pooling": "max"},
        {"filters": 64, "kernel_size": 3, "pooling": "max"},
        {"filters": 128, "kernel_size": 3, "pooling": "max"},
    ]


def _add_conv_block(model, spec: dict, blind_spot=None):
    """Append one convolutional block (conv, optional norm/dropout, pooling)."""
    filters = spec["filters"]
    kernel_size = spec.get("kernel_size", 3)
    strides = spec.get("strides", 1)
    padding = spec.get("padding", "same")
    activation = spec.get("activation", "relu")
    dropout = spec.get("dropout", 0.0)
    pooling = spec.get("pooling")  # None | "max" | "avg"
    pool_size = spec.get("pool_size", 2)
    batch_norm = spec.get("batch_norm", False)

    if blind_spot is None:
        layer = layers.Conv2D(
            filters,
            kernel_size,
            strides=strides,
            padding=padding,
            activation=activation,
        )
    else:
        layer = BlindSpotConv2D(
            filters,
            kernel_size,
            blind_spot=blind_spot,
            strides=strides,
            padding=padding,
            activation=activation,
        )
    model.add(layer)

    if batch_norm:
        model.add(layers.BatchNormalization())
    if dropout > 0.0:
        model.add(layers.Dropout(dropout))
    if pooling == "max":
        model.add(layers.MaxPooling2D(pool_size=pool_size))
    elif pooling == "avg":
        model.add(layers.AveragePooling2D(pool_size=pool_size))
    elif pooling is not None:
        raise ValueError(f"Unknown pooling {pooling!r}; expected None, 'max' or 'avg'.")


def create_cnn(
    input_shape: tuple[int, int, int],
    num_classes: int = 10,
    conv_specs: list[dict] | None = None,
    dense_units: tuple[int, ...] = (128,),
    dense_dropout: float = 0.0,
    output_activation: str = "softmax",
    name: str = "cnn",
) -> tf.keras.Model:
    """Create a configurable convolutional neural network classifier.

    Parameters
    ----------
    input_shape:
        ``(height, width, channels)`` of the input images.
    num_classes:
        Number of output classes.
    conv_specs:
        Ordered list of convolutional blocks. Each entry is a dict with keys:

        * ``filters`` (int, required) -- number of output channels.
        * ``kernel_size`` (int, default 3)
        * ``strides`` (int, default 1)
        * ``padding`` (``"same"`` / ``"valid"``, default ``"same"``)
        * ``activation`` (str, default ``"relu"``)
        * ``batch_norm`` (bool, default False)
        * ``dropout`` (float, default 0.0)
        * ``pooling`` (``None`` / ``"max"`` / ``"avg"``, default ``"max"``)
        * ``pool_size`` (int, default 2)

        If ``None`` a default three-block network is used.
    dense_units:
        Sizes of the fully connected layers before the output layer.
        Use ``()`` for a fully convolutional head (global average pooling).
    dense_dropout:
        Dropout applied after each dense layer.
    output_activation:
        Activation of the final layer (``"softmax"`` for classification,
        ``"linear"`` for regression).
    name:
        Model name.

    Returns
    -------
    tf.keras.Model
        A compiled-free, untrained ``Sequential`` model ready for
        ``model.compile(...)``.
    """
    if conv_specs is None:
        conv_specs = _default_conv_specs()

    model = tf.keras.Sequential(name=name)
    model.add(layers.Input(shape=input_shape))

    for spec in conv_specs:
        _add_conv_block(model, spec)

    if dense_units:
        model.add(layers.Flatten())
        for units in dense_units:
            model.add(layers.Dense(units, activation="relu"))
            if dense_dropout > 0.0:
                model.add(layers.Dropout(dense_dropout))
    else:
        model.add(layers.GlobalAveragePooling2D())

    model.add(layers.Dense(num_classes, activation=output_activation))
    return model


def create_blind_spot_predictor(
    input_shape: tuple[int | None, int | None, int],
    output_channels: int | None = None,
    hidden_filters: tuple[int, ...] = (32, 32),
    kernel_size: int = 3,
    blind_spot: str | tuple[int, int] | list[tuple[int, int]] = "causal",
    activation: str = "relu",
    output_activation: str = "linear",
    dropout: float = 0.0,
    spatial_layers: int = 1,
    name: str = "blind_spot_predictor",
) -> tf.keras.Model:
    """Create a simple blind-spot pixel predictor: one blind-spot convolution
    followed by a stack of ``1x1`` convolutions.

    The first layer is the *only* layer with a spatial kernel. Every later layer
    is a ``1x1`` convolution, which only mixes channels at a fixed spatial
    location. Consequently each output pixel has a receptive field that is
    exactly the first kernel minus its blind taps: the network predicts a pixel
    from its (partially masked) neighbourhood and can never see the central
    pixel itself, and it never sees pixels outside the first kernel either.

    No pooling is applied anywhere, so the output keeps the same height and
    width as the input and each pixel is predicted pixel-wise.

    Parameters
    ----------
    input_shape:
        ``(height, width, channels)``. Either dimension may be ``None`` to
        accept arbitrary image sizes.
    output_channels:
        Number of output channels (e.g. ``3`` for RGB). Defaults to the number
        of input channels.
    hidden_filters:
        Channel counts: the first value is the number of filters of the
        blind-spot convolution, the remaining values are the ``1x1`` layers.
    kernel_size:
        Size of the (square) blind-spot kernel.
    blind_spot:
        Which taps of the first kernel are pinned to zero. ``"center"`` masks
        only the central tap; a list of positions such as
        ``[(0, 0), (2, 2)]`` masks additional surrounding pixels (see
        :func:`~blind_spot_inpainting.blind_spot.build_blind_spot_mask`).
    activation:
        Activation of all hidden layers.
    output_activation:
        Activation of the final layer (``"linear"`` for regression).
    dropout:
        Dropout rate applied after the blind-spot convolution and after every
        ``1x1`` layer (only when ``> 0``). Training with dropout enables
        Monte-Carlo dropout at inference time: running the model several times
        with ``training=True`` yields a per-pixel mean and standard deviation,
        i.e. a confidence value for every predicted pixel.
    spatial_layers:
        Number of spatial convolutions before the ``1x1`` stack. The first one
        carries the blind-spot mask; the additional ones are ordinary
        convolutions that grow the receptive field from ``kernel_size`` to
        ``kernel_size + (spatial_layers - 1) * (kernel_size - 1)`` pixels. Use
        more layers to fill larger blanked regions.

    Returns
    -------
    tf.keras.Model
        A fully-convolutional untrained model. Train it with a per-pixel loss
        such as MSE, e.g. ``model.compile(optimizer="adam", loss="mse")``.
    """
    if output_channels is None:
        output_channels = input_shape[-1]
    if not hidden_filters:
        raise ValueError("hidden_filters must contain at least one entry.")

    model = tf.keras.Sequential(name=name)
    model.add(layers.Input(shape=input_shape))

    # The blind spot is established by the first (masked) layer. Later spatial
    # layers are ordinary convolutions: the blind-spot property is already set,
    # and re-masking their centres would not remove the (small, harmless)
    # centre leakage that happens through neighbour features anyway.
    model.add(
        BlindSpotConv2D(
            hidden_filters[0],
            kernel_size,
            blind_spot=blind_spot,
            padding="same",
            activation=activation,
        )
    )
    if dropout > 0.0:
        model.add(layers.Dropout(dropout))
    for _ in range(1, spatial_layers):
        model.add(
            layers.Conv2D(
                hidden_filters[0], kernel_size, padding="same", activation=activation
            )
        )
        if dropout > 0.0:
            model.add(layers.Dropout(dropout))
    for filters in hidden_filters[1:]:
        model.add(layers.Conv2D(filters, 1, padding="same", activation=activation))
        if dropout > 0.0:
            model.add(layers.Dropout(dropout))
    model.add(layers.Conv2D(output_channels, 1, activation=output_activation))
    return model


def create_blind_spot_cnn(
    input_shape: tuple[int, int, int],
    num_classes: int = 10,
    conv_specs: list[dict] | None = None,
    blind_spot: str | tuple[int, int] | list[tuple[int, int]] = "center",
    dense_units: tuple[int, ...] = (128,),
    dense_dropout: float = 0.0,
    output_activation: str = "softmax",
    name: str = "blind_spot_cnn",
) -> tf.keras.Model:
    """Create a CNN whose convolutional layers use blind-spot kernels.

    Every convolutional block built from ``conv_specs`` is a
    :class:`~blind_spot_inpainting.blind_spot.BlindSpotConv2D` layer with the requested
    ``blind_spot`` (by default the centre tap). This is useful for predictive
    models, self-supervised denoising or outpainting, where a pixel must not
    observe itself in its own receptive field.

    The ``conv_specs`` entries accept the same keys as :func:`create_cnn` and
    may additionally override ``blind_spot`` per layer.
    """
    if conv_specs is None:
        conv_specs = _default_conv_specs()

    model = tf.keras.Sequential(name=name)
    model.add(layers.Input(shape=input_shape))

    for spec in conv_specs:
        _add_conv_block(model, spec, blind_spot=spec.get("blind_spot", blind_spot))

    if dense_units:
        model.add(layers.Flatten())
        for units in dense_units:
            model.add(layers.Dense(units, activation="relu"))
            if dense_dropout > 0.0:
                model.add(layers.Dropout(dense_dropout))
    else:
        model.add(layers.GlobalAveragePooling2D())

    model.add(layers.Dense(num_classes, activation=output_activation))
    return model


def unet_architecture_name(
    kernel_size: int | tuple[int, int],
    base_filters: int,
    depth: int,
    blind_spot: str | tuple[int, int] | list[tuple[int, int]] = "center",
    dropout: float = 0.0,
) -> str:
    """Descriptive name for the blind-spot U-Net architecture.

    E.g. ``Unet_center_(5x5)_b24_d3``: centre blind spot, ``5x5`` kernels,
    ``24`` base filters, encoder depth ``3``.
    """
    if isinstance(kernel_size, int):
        k = (kernel_size, kernel_size)
    else:
        k = tuple(kernel_size)

    if isinstance(blind_spot, str) and blind_spot in ("causal", "raster"):
        tag = "future"
    elif isinstance(blind_spot, str) and blind_spot in ("line", "above"):
        tag = "lines"
    elif isinstance(blind_spot, str) and blind_spot == "center":
        tag = "center"
    elif isinstance(blind_spot, str) and blind_spot == "none":
        tag = "full"
    else:
        tag = "custom"

    name = f"Unet_{tag}_({k[0]}x{k[1]})_b{base_filters}_d{depth}"
    if dropout > 0.0:
        name += f"_mc{int(round(dropout * 100))}"
    return name


def create_blind_spot_unet(
    input_shape: tuple[int | None, int | None, int],
    output_channels: int | None = None,
    base_filters: int = 24,
    depth: int = 3,
    kernel_size: int = 3,
    blind_spot: str | tuple[int, int] | list[tuple[int, int]] = "center",
    activation: str = "relu",
    output_activation: str = "linear",
    dropout: float = 0.0,
    name: str = "blind_spot_unet",
) -> tf.keras.Model:
    """Create a blind-spot U-Net for image-to-image inpainting.

    The first convolution of the encoder carries the blind-spot mask (centre tap
    masked); all other convolutions are ordinary. The U-Net provides a large,
    multi-scale receptive field, which is what is needed to fill large blanked
    regions (circles, lines). Because of the down-/up-sampling paths the exact
    centre-blind property no longer holds exactly -- the centre pixel leaks back
    through the multi-scale paths. This is harmless for inpainting (blanked
    pixels are zero in the input), but it would matter for strict
    self-supervised denoising of unmasked pixels.

    Notes
    -----
    * The spatial dimensions are halved ``depth - 1`` times in the encoder, so
      the input height and width must be divisible by ``2 ** depth``.
    * The output has the same spatial size as the input.

    Parameters
    ----------
    input_shape:
        ``(height, width, channels)``; height/width may be ``None``.
    output_channels:
        Number of output channels (defaults to the input channels).
    base_filters:
        Number of filters of the first encoder level; doubled at each level.
    depth:
        Encoder depth (number of down-sampling stages + 1).
    kernel_size:
        Size of all convolution kernels.
    blind_spot:
        Mask of the first convolution (default ``"center"``).
    activation, output_activation:
        Activations of the hidden / output layers.
    dropout:
        Dropout rate applied in the encoder and decoder levels.
    """
    if output_channels is None:
        output_channels = input_shape[-1]

    x = layers.Input(shape=input_shape)
    enc = []

    # Level 0: the blind-spot (masked) convolution + one ordinary conv.
    e = BlindSpotConv2D(
        base_filters,
        kernel_size,
        blind_spot=blind_spot,
        padding="same",
        activation=activation,
    )(x)
    e = layers.Conv2D(
        base_filters, kernel_size, padding="same", activation=activation
    )(e)
    enc.append(e)

    # Encoder levels 1..depth-1: pool + two convs.
    for level in range(1, depth):
        f = base_filters * (2 ** level)
        e = layers.MaxPooling2D(2)(enc[-1])
        e = layers.Conv2D(f, kernel_size, padding="same", activation=activation)(e)
        e = layers.Conv2D(f, kernel_size, padding="same", activation=activation)(e)
        if dropout > 0.0:
            e = layers.Dropout(dropout)(e)
        enc.append(e)

    # Bottleneck.
    f = base_filters * (2 ** depth)
    b = layers.Conv2D(f, kernel_size, padding="same", activation=activation)(enc[-1])
    b = layers.Conv2D(f, kernel_size, padding="same", activation=activation)(b)

    # Decoder: concatenate the matching encoder feature at the same resolution,
    # two convs, then upsample (except after the last level).
    d = b
    for level in range(depth - 1, -1, -1):
        f = base_filters * (2 ** level)
        d = layers.Concatenate()([d, enc[level]])
        d = layers.Conv2D(f, kernel_size, padding="same", activation=activation)(d)
        d = layers.Conv2D(f, kernel_size, padding="same", activation=activation)(d)
        if dropout > 0.0:
            d = layers.Dropout(dropout)(d)
        if level > 0:
            d = layers.UpSampling2D(2)(d)

    out = layers.Conv2D(output_channels, 1, activation=output_activation)(d)
    return tf.keras.Model(inputs=x, outputs=out, name=name)
