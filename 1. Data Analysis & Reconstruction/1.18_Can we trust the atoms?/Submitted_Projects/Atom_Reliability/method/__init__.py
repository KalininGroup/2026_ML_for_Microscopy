"""Can we trust the atoms? One call: method.predict(image) -> positions, confidences and green/red flags."""
from .pipeline import Prediction, predict

__all__ = ["predict", "Prediction"]
