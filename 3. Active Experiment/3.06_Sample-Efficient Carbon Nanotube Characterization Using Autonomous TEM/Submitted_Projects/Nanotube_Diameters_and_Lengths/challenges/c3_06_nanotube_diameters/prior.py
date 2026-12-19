"""What the reactor log alone says about the diameters, as a generative prior fitted on train/ only.

Seen in the 33 training syntheses:
- the main population has median 0.85 x catalyst diameter, always (a tube grows slightly thinner than its particle);
- all populations of a sample share one ln-width, 0.10-0.35, not explained by the log;
- thin tubes (median < ~2.2 nm) come as single-walled plus a double-walled share 1.35 x wider;
- 9 of 33 samples hold a second population (a second catalyst size) with 22-38 % of the tubes, 0.39-17.4 nm.
The 0.85 law is given some slack, because other syntheses may break it (e.g. catalyst coarsening when hot)."""
import pathlib, re, sys, tomllib
import numpy as np

Q = (np.arange(200) + .5) / 200


def reactor(text):
    return [float(v) for v in re.findall(r"= ([\d.]+)", text.split("\n")[0])]


def draw(log, n, rng, slack=(.8, .02, .35)):
    """n draws: m1, m2 (medians), w2 (share of population 2), s (ln width), f (double-walled share)."""
    cat, *_ = log
    tight = rng.random(n) < slack[0]
    m1 = .85 * cat * np.exp(np.where(tight, slack[1], slack[2]) * rng.standard_normal(n))
    two = rng.random(n) < .28
    return dict(m1=m1, m2=np.exp(rng.uniform(np.log(.38), np.log(19), n)), w2=np.where(two, rng.uniform(.2, .42, n), 0),
                s=rng.uniform(.09, .37, n), f=rng.uniform(.1, .5, n))


def components(p):
    """Weights, medians (n, 4) of the lognormal mixture; a double-walled partner only for thin populations."""
    f1, f2 = np.where(p["m1"] < 2.2, p["f"], 0), np.where(p["m2"] < 2.2, p["f"], 0)
    w = np.stack([(1 - p["w2"]) * (1 - f1), (1 - p["w2"]) * f1, p["w2"] * (1 - f2), p["w2"] * f2], 1)
    return w, np.stack([p["m1"], 1.35 * p["m1"], p["m2"], 1.35 * p["m2"]], 1)


def quantiles(p, rng, k=600):
    """Quantile function of each draw at Q, by sampling."""
    w, m = components(p)
    c = (rng.random((len(w), k))[..., None] > np.cumsum(w, 1)[:, None, :-1]).sum(-1)
    x = np.sort(np.maximum(np.take_along_axis(m, c, 1) * np.exp(p["s"][:, None] * rng.standard_normal(c.shape)), .4), 1)
    return x[:, ((np.arange(len(Q)) + .5) / len(Q) * k).astype(int)]


def estimate(q, w=None):
    """Quantile-wise (weighted) median: minimises the expected 1-Wasserstein distance."""
    w = np.full(len(q), 1 / len(q)) if w is None else w / w.sum()
    o = np.argsort(q, 0)
    c = np.cumsum(w[o], 0)
    return np.sort(np.take_along_axis(q, o, 0)[(c > .5).argmax(0), np.arange(q.shape[1])])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    out = {f.stem: estimate(quantiles(draw(reactor(f.read_text()), 4000, rng), rng)) for f in pathlib.Path(sys.argv[1]).glob("*.toml")}
    np.savez(sys.argv[2], **out)
