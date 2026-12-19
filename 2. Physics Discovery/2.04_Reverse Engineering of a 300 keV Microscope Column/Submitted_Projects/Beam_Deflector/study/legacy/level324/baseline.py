"""All-prior and rising-direction L2 inversion on the first 38 camera frames."""
from common import *
def rising(frames):
    import estimate
    pred=estimate.infer(convert38(frames[:38]))
    return fill(pred["estimates"])
