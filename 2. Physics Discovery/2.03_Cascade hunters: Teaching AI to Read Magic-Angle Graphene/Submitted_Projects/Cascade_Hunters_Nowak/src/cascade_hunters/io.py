"""Loaders for the dataset https://huggingface.co/datasets/omniscale-ai/cascade-hunters.

The dataset is downloaded once (huggingface_hub.snapshot_download). Set CASCADE_HUNTERS_DATA=/path to use a local copy.
All maps are arrays (n_bias, n_gate) or (n_w, n_nu)-like with energy first; plot them with energy on x.
"""
import os, csv, json
from functools import lru_cache
from pathlib import Path
import numpy as np
from ._pseudoexp import TheoryCascade

REPO = "omniscale-ai/cascade-hunters"


@lru_cache(None)
def data_dir():
    """Local path of the dataset: $CASCADE_HUNTERS_DATA or a cached snapshot from the Hugging Face Hub."""
    p = os.environ.get("CASCADE_HUNTERS_DATA")
    if p:
        return Path(p).expanduser()
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(REPO, repo_type="dataset", revision="1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc"))


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def theory_index():
    """List of dicts: name, theta, eps, w0w1, xi_nm, T_K, n_points, nu_max (one per IPT cascade)."""
    rows = _rows(data_dir() / "theory/ipt/index.csv")
    for r in rows:
        for k in ("theta", "eps", "w0w1", "xi_nm", "T_K", "nu_max"):
            r[k] = float(r[k])
        r["n_points"] = int(r["n_points"])
    return rows


def load_theory(name, mirror=True):
    """IPT cascade as a TheoryCascade (w [meV], nu, Af, Ac (n_nu, n_w), meta).

    mirror=True adds nu < 0 by particle-hole symmetry, A(w, -nu) = A(-w, nu), so nu spans -4..4."""
    r = np.load(data_dir() / f"theory/ipt/{name}.npz")
    meta = dict(name=name, params=json.loads(str(r["params_json"])), T=float(r["T_K"]), solver=str(r["solver"]),
                mu=r["mu"], n_f=r["n_f"], sigma=r["sigma"])
    meta["nu_exact"] = r["nu"]                 # filling reached by the solver (within ~1e-4 of the nominal grid)
    nu = np.round(r["nu"], 2)                  # nominal grid (steps of 0.1), as used to generate the pseudo-experiments
    c = TheoryCascade(r["w"], nu, r["A_f"].astype(float), r["A_c"].astype(float), meta)
    return mirrored(c) if mirror else c


def mirrored(c):
    """Add the nu < 0 side: A(w, -nu) = A(-w, nu). Needs a symmetric w grid."""
    assert np.allclose(c.w, -c.w[::-1]), "w grid is not symmetric"
    neg = c.nu > 1e-9
    return TheoryCascade(c.w, np.concatenate([-c.nu[neg][::-1], c.nu]),
                         np.concatenate([c.Af[neg][::-1, ::-1], c.Af]), np.concatenate([c.Ac[neg][::-1, ::-1], c.Ac]),
                         dict(c.meta, mirrored=True))


def pseudo_ids(split="dev", level=None):
    ids = sorted(p.name for p in (data_dir() / "pseudo" / split).iterdir() if p.is_dir())
    if level is None:
        return ids
    return [i for i in ids if load_pseudo(i, split)["meta"]["level"] == level]


def load_pseudo(pid, split="dev"):
    """Pseudo-experiment: dict(bias [mV], gate [V], didv [nS], current [nA], meta). Arrays are (n_bias, n_gate)."""
    d = data_dir() / "pseudo" / split / pid
    out = {k: np.load(d / f"{k}.npy").astype(float) for k in ("bias", "gate", "didv", "current")}
    out["meta"] = json.loads((d / "meta.json").read_text())
    return out


def dev_answers():
    """Answers of the dev split: dict id -> dict(level, theta, eps, w0w1, cascade, profile)."""
    out = {}
    for r in _rows(data_dir() / "pseudo/dev/answers.csv"):
        for k in ("theta", "eps", "w0w1"):
            r[k] = float(r[k])
        out[r["id"]] = r
    return out


def list_experiments():
    """dict dataset id -> list of panels (e.g. {'wong2020': ['fig1c_low_res', ...]})."""
    root = data_dir() / "experiment"
    return {d.name: sorted(p.stem for p in d.glob("*.npz")) for d in sorted(root.iterdir()) if d.is_dir()}


def load_experiment(dataset, panel):
    """One panel of a real dataset: dict of its arrays + 'meta' (the dataset meta.json) + 'panel_meta'."""
    d = data_dir() / "experiment" / dataset
    r = np.load(d / f"{panel}.npz")
    out = {k: r[k] for k in r.files}
    meta = json.loads((d / "meta.json").read_text())
    out["meta"] = meta
    out["panel_meta"] = meta.get("panels", {}).get(panel, {})
    return out


def gate_to_nu(gate, panel_meta=None, V_cnp=0.0, dV_per_nu=9.5):
    """Nominal filling of a gate axis. With panel_meta, uses its gate_to_filling calibration when present."""
    cal = (panel_meta or {}).get("gate_to_filling") or {}
    if "V_g_nu_minus4" in cal and "V_g_nu_plus4" in cal:
        V_cnp = 0.5 * (cal["V_g_nu_minus4"] + cal["V_g_nu_plus4"])
        dV_per_nu = (cal["V_g_nu_plus4"] - cal["V_g_nu_minus4"]) / 8
    return (np.asarray(gate) - V_cnp) / dV_per_nu
