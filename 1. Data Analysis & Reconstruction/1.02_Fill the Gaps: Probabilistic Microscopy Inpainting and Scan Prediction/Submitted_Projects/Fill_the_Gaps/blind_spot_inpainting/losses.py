"""Per-pixel losses for the blind-spot predictors.

The default MSE loss averages the prediction towards the conditional mean of
the possible values, which visibly blurs fine detail. The alternatives trade
sharpness for other properties:

* ``l1``    -- mean absolute error; sharper than MSE (median-like).
* ``ssim``  -- ``1 - SSIM``; structural similarity keeps local structure.
* ``hybrid``-- ``L1 + ssim_weight * (1 - SSIM) + grad_weight * gradient-MSE``;
              penalises blur (SSIM) and washed-out edges (image gradients).

All losses work with Keras 2 and Keras 3 and are registered for serialization,
so models trained with them can be saved and loaded. ``HybridLoss`` is a class
(not a lambda) precisely so that its ``ssim_weight``/``grad_weight`` parameters
survive ``model.save()`` / ``load_model()``.
"""

from __future__ import annotations

import tensorflow as tf

try:  # Keras 3 (TF >= 2.16)
    from tensorflow.keras.saving import register_keras_serializable
except ImportError:  # Keras 2 (TF < 2.16)
    from tensorflow.keras.utils import register_keras_serializable

__all__ = [
    "mse_loss",
    "mae_loss",
    "ssim_loss",
    "gradient_loss",
    "hybrid_loss",
    "HybridLoss",
    "get_loss",
    "load_trained_model",
]


@register_keras_serializable(package="blind_spot_inpainting")
def mse_loss(y_true, y_pred) -> tf.Tensor:
    return tf.reduce_mean(tf.square(y_true - y_pred))


@register_keras_serializable(package="blind_spot_inpainting")
def mae_loss(y_true, y_pred) -> tf.Tensor:
    return tf.reduce_mean(tf.abs(y_true - y_pred))


@register_keras_serializable(package="blind_spot_inpainting")
def ssim_loss(y_true, y_pred) -> tf.Tensor:
    """Structural-similarity loss (``1 - SSIM``), images in ``[0, 1]``."""
    return 1.0 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))


@register_keras_serializable(package="blind_spot_inpainting")
def gradient_loss(y_true, y_pred) -> tf.Tensor:
    """MSE between the image gradients of prediction and target."""
    dy_t, dx_t = tf.image.image_gradients(y_true)
    dy_p, dx_p = tf.image.image_gradients(y_pred)
    return tf.reduce_mean(tf.square(dy_p - dy_t)) + tf.reduce_mean(
        tf.square(dx_p - dx_t)
    )


@register_keras_serializable(package="blind_spot_inpainting")
def hybrid_loss(
    y_true, y_pred, ssim_weight: float = 0.5, grad_weight: float = 0.25
) -> tf.Tensor:
    return (
        mae_loss(y_true, y_pred)
        + ssim_weight * ssim_loss(y_true, y_pred)
        + grad_weight * gradient_loss(y_true, y_pred)
    )


@register_keras_serializable(package="blind_spot_inpainting")
class HybridLoss:
    """Serializable wrapper of :func:`hybrid_loss` with configurable weights."""

    def __init__(self, ssim_weight: float = 0.5, grad_weight: float = 0.25):
        self.ssim_weight = float(ssim_weight)
        self.grad_weight = float(grad_weight)

    def __call__(self, y_true, y_pred) -> tf.Tensor:
        return hybrid_loss(y_true, y_pred, self.ssim_weight, self.grad_weight)

    def get_config(self) -> dict:
        return {"ssim_weight": self.ssim_weight, "grad_weight": self.grad_weight}

    @classmethod
    def from_config(cls, config: dict) -> "HybridLoss":
        return cls(**config)


def get_loss(name: str = "mse", ssim_weight: float = 0.5, grad_weight: float = 0.25):
    """Return the loss for a name: ``mse``, ``l1``, ``ssim`` or ``hybrid``.

    All returned losses are serializable (module functions or a registered
    class), so models compiled with them can be saved and reloaded.
    """
    name = (name or "mse").lower()
    if name == "mse":
        return mse_loss
    if name == "l1":
        return mae_loss
    if name == "ssim":
        return ssim_loss
    if name == "hybrid":
        return HybridLoss(ssim_weight, grad_weight)
    raise ValueError(f"Unknown loss {name!r}; expected mse, l1, ssim or hybrid.")


def load_trained_model(path: str) -> tf.keras.Model:
    """Load a trained model, tolerating checkpoints whose hybrid loss was saved
    as an anonymous lambda by earlier versions of this package.

    Loading only needs the weights for evaluation; the restored loss (if the
    fallback path is taken) is not relevant for predictions.

    The fallback uses ``compile=False``, which exists in both Keras 2 and
    Keras 3 and sidesteps loss deserialisation entirely.
    """
    try:
        return tf.keras.models.load_model(path)
    except (ValueError, TypeError) as exc:
        if "lambda" not in str(exc).lower() and "Unknown loss" not in str(exc):
            raise
        return tf.keras.models.load_model(path, compile=False)
