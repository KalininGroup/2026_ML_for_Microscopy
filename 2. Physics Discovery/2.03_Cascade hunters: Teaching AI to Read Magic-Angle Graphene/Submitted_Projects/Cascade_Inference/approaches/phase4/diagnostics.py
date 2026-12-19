"""Physical feature distances and classifier extrapolation, never used to choose P."""
import numpy as np
from cascade_hunters.forward import Grid
from scipy.interpolate import interp1d

from approaches.a3 import extract as a3
from approaches.a3.matcher import Matcher, huber
from approaches.a4 import features as a4, models

from .matching import gate_factor
from .observables import finite


def eligible(sample):
    """Same support rule here and in the canonical coordinator. No endpoint padding."""
    b, g, d = (sample[k] for k in ("bias", "gate", "didv"))
    x = g * gate_factor(g)
    result = {}
    bias = Grid.like("wong2020-low").bias
    if b[0] <= bias[0] + 2.e-5 and b[-1] >= bias[-1] - 2.e-5 and max(abs(x)) >= 30:
        query = np.clip(bias, b[0], b[-1])
        y = interp1d(b, d, axis=0, assume_sorted=True, bounds_error=True)(query)
        result["a1"] = dict(bias=bias, gate=x, didv=y)
    if b[0] <= -60 and b[-1] >= 60:
        if max(abs(x)) >= 28:
            result["a3"] = dict(bias=b, gate=x, didv=d)
        for name, mult in (("a4", 1.), ("a4_small", .9), ("a4_large", 1.1)):
            if x[0] * mult <= -27 and x[-1] * mult >= 27:
                result[name] = dict(bias=b, gate=x * mult, didv=d)
    return result


def a3_diagnostic(sample, matcher):
    f = a3.extract(sample["bias"], sample["gate"], sample["didv"])
    point, i, coord, fallbacks = matcher.select(f)
    distances, _, _ = matcher.distances(f)
    if i is None:
        return dict(point=point, loss=None, fallbacks=fallbacks, features=finite(f))
    z, families = {}, {}
    for family, key in coord:
        ref = matcher.mu[i, matcher.col[key]]
        z[key] = (f[key] - matcher.bias.get(key, 0.) - ref) / matcher.scale[key]
        families.setdefault(family, []).append(float(huber(z[key], matcher.c)))
    contributions = {k: float(np.mean(v)) for k, v in families.items()}
    if not np.isclose(np.mean(list(contributions.values())), distances[i]):
        raise ValueError("A3 loss decomposition")
    return dict(point=point, loss=float(distances[i]), fallbacks=fallbacks, features=finite(f),
                z=finite(z), families=contributions, top=[(matcher.points[j].tolist(), float(distances[j]))
                                                        for j in np.argsort(distances, kind="stable")[:5]])


def pca_rms(prep, features):
    z = (features - prep["mu_x"]) / prep["sd_x"]
    q = prep["proj"] / np.linalg.norm(prep["proj"], axis=0)
    if not np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1.e-8):
        raise ValueError("PCA basis changed")
    return float(np.sqrt(np.mean((z - (z @ q) @ q.T) ** 2)))


def a4_diagnostic(sample, model):
    f = a4.extract_features(sample["bias"], sample["gate"], sample["didv"], verify_support=True)
    prep = model["prep"]
    logits = models.predict_logits(model, f)
    order = np.argsort(-logits, kind="stable")
    first, second = order[:2]
    margin = float(logits[first] - logits[second])
    changes = {}
    for name, sl in (("map", slice(0, 972)), ("fermi", slice(972, 1404)), ("dos", slice(1404, None))):
        altered = f.copy()
        altered[sl] = prep["mu_x"][sl]
        l = models.predict_logits(model, altered)
        changes[name] = margin - float(l[first] - l[second])
    return dict(point=model["vocab"][first].tolist(), rms=pca_rms(prep, f),
                top=[(model["vocab"][k].tolist(), float(logits[k])) for k in order[:5]],
                margin=margin, margin_loss=changes)


class Diagnostics:
    def __init__(self, params, artifact):
        # refs imports the A3 extractor from its own staged directory.
        from approaches.a3.refs import reference_table
        rows, mu, _ = reference_table(tuple(params["phases"]), a3.ALL_FEATURES)
        self.matcher = Matcher(rows, mu, a3.ALL_FEATURES, params)
        self.model = models.load_artifact(artifact)

    def evaluate(self, sample):
        supported = eligible(sample)
        result = {}
        if "a3" in supported:
            result["a3"] = a3_diagnostic(supported["a3"], self.matcher)
        if "a4" in supported:
            result["a4"] = a4_diagnostic(supported["a4"], self.model)
        return result
