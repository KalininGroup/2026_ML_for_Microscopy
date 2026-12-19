"""Ensemble predictions and per-image records.

A record is one (region, view) prediction with its error, saved to CSV:
    kind, held_out, trained_on, specimen, roi, view, modality,
    true, pred, err, spread, amb        (all percentages)
Test records use the final 5-member ensembles; inner records train
3-member ensembles on ONE training specimen and check on ANOTHER, so the
held-out specimen is never involved (used to choose decision rules fairly).
"""

import time
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .data import normalise
from .records_io import FIELDS, read_records, write_csv
from .train import train_member


@torch.no_grad()
def ensemble_probability(models, img, device):
    """Per-member probability maps, shape (n_members, H, W), as a torch tensor."""
    x = torch.tensor(normalise(img))[None, None].to(device)
    return torch.stack([torch.sigmoid(m(x))[0, 0] for m in models])


@torch.no_grad()
def fraction(models, img, device):
    """Carbide area fraction (0..1): share of pixels with ensemble-mean probability > 0.5."""
    probs = ensemble_probability(models, img, device)
    return (probs.mean(0) > C.PROB_THRESHOLD).float().mean().item()


@torch.no_grad()
def ensemble_mask(models, img, device):
    """(boolean mask, mean probability map) as numpy arrays."""
    mean = ensemble_probability(models, img, device).mean(0).cpu().numpy()
    return mean > C.PROB_THRESHOLD, mean


@torch.no_grad()
def ens_features(models, img, device):
    """(fraction, member spread, ambiguous share), all 0..1.

    spread = std of the members' own fractions; amb = share of pixels whose
    mean probability is between 0.2 and 0.8.
    """
    probs = ensemble_probability(models, img, device)
    mean = probs.mean(0)
    frac = (mean > C.PROB_THRESHOLD).float().mean().item()
    members = [(p > C.PROB_THRESHOLD).float().mean().item() for p in probs]
    lo, hi = C.AMBIGUOUS
    amb = ((mean > lo) & (mean < hi)).float().mean().item()
    return frac, float(np.std(members)), amb


def records(dataset, models, regions, views, modality, kind, trained_on, held_out, device):
    out = []
    for r in regions:
        true = float(dataset.label(r["roi"]).mean())
        for v in views:
            f, sd, amb = ens_features(models, dataset.image(r["roi"], v), device)
            out.append(dict(kind=kind, held_out=held_out, trained_on=trained_on, specimen=r["specimen"],
                            roi=r["roi"], view=v, modality=modality, true=true * 100, pred=f * 100,
                            err=abs(f - true) * 100, spread=sd * 100, amb=amb * 100))
    return out


def test_records(dataset, ensembles, device, out_path=None):
    """Records for every held-out specimen, using {(modality, held_out): models}."""
    rows = []
    for held_out, train, test in dataset.folds():
        tag = "+".join(sorted({r["specimen"] for r in train}))
        for modality, views in C.MODALITIES.items():
            rows += records(dataset, ensembles[(modality, held_out)], test, views, modality, "test", tag, held_out, device)
    if out_path:
        write_csv(out_path, rows, FIELDS)
    return rows


def inner_records(dataset, out_path, device, n=C.N_INNER, verbose=True):
    """Train on specimen A, check on specimen B, for all ordered pairs x {BSE, SE}.

    Resumable: pairs already present in out_path are skipped. Models are not saved.
    """
    out_path = Path(out_path)
    done = read_records(out_path) if out_path.exists() else []
    finished = {(d["trained_on"], d["specimen"], d["modality"]) for d in done}
    specs = sorted({r["specimen"] for r in dataset.regions})
    t0 = time.time()
    for a in specs:
        for b in specs:
            if a == b:
                continue
            for modality, views in C.MODALITIES.items():
                if (a, b, modality) in finished:
                    if verbose:
                        print(f"skip {a} -> {b} [{modality}] (already saved)")
                    continue
                tr = [r for r in dataset.regions if r["specimen"] == a]
                va = [r for r in dataset.regions if r["specimen"] == b]
                models = [train_member(dataset, tr, s, views, device) for s in range(n)]
                new = records(dataset, models, va, views, modality, "inner", a, None, device)
                done += new
                write_csv(out_path, done, FIELDS)
                if verbose:
                    print(f"{a:11s} -> {b:11s} [{modality}] mean err {np.mean([x['err'] for x in new]):5.1f} pp"
                          f" | {time.time() - t0:.0f}s")
    return done
