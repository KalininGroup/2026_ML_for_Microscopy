"""Simple scores people use today, for comparison. Smoothness is the inverse of the usual Laplacian 'sharpness', which noise raises."""
import numpy as np
from scipy.ndimage import laplace
import afmq, afmq_v1

def all_scores(f, b, size):
    r = afmq.score(f, b, size); a = afmq.flatten(f)
    return {"Q (ours)": r["Q"], "Q, first version": afmq_v1.score(f, b, size)["Q"], "Fwd/bwd correlation": r["corr"], "Correlation x clean": r["corr"] * r["clean"], "Smoothness (inverse Laplacian)": a.var() / laplace(a).var(), "Roughness Rq": a.std()}, r
