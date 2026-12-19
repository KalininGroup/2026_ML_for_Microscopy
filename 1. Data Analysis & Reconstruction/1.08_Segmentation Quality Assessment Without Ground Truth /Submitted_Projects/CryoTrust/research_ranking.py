"""Blind Dataset 3 methods adapted from Chelsea Zhao's visible_damage study, 19c85b6."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments import sha, write_csv, write_json
from prepare import fingerprint
from quality import rank_masks
from viewer_data import SLOTS, load_case, manifest, vacuum_statistics


METHODS = {
    'boundary_blend': (
        'Boundary Blend',
        'Centered outer contrast and lamella alignment blend, scaled within A–D. '
        'Uses outer contrast alone when no stable lamella transition exists.'),
    'chelsea_three_way': (
        'Chelsea 50/40/10',
        '50% boundary blend, 40% negative vacuum SD and 10% peer Dice. '
        'Relative evidence within A–D only. Review 16-bit cases manually.'),
}


def alignment(grey, mask):
    """Mean adjacent jump across lamella edges with stable labels 3 px farther out."""
    samples = []
    for g, m in ((grey, mask), (grey.T, mask.T)):
        left, right = m[:, 3:-4], m[:, 4:-3]
        edge = (left == 2) != (right == 2)
        stable = (m[:, :-7] == left) & (m[:, 7:] == right)
        y, x = np.nonzero(edge & stable)
        samples.append(np.abs(g[y, x+3] - g[y, x+4]))
    jumps = np.concatenate(samples)
    return float(jumps.mean()) if jumps.size else None


def scale(values):
    """Use per-frame range normalization. Constant features contribute zero."""
    x = np.asarray(values, dtype=float)
    if x.shape != (4,) or not np.isfinite(x).all():
        raise ValueError('Expected four finite measurements in slot order')
    span = np.ptp(x)
    return (x - x.mean()) / span if span else np.zeros_like(x)


def combine(blends, deviations, peers, *, areas=None):
    b, v, p = scale(blends), -scale(deviations), scale(peers)
    main = .5*b + .4*v + .1*p
    if areas is None:
        return b, main
    return dict(boundary=b, standard=.6*b+.4*v, high_vac=.2*b+.8*v, three_way=main,
                equal=(b+v+p)/3, vac_area=.6*b-.4*scale(areas))


def score_case(image, masks, rows, *, trials=False):
    """Return both full-precision vectors in A–D order, regardless of original rank."""
    by_slot = {r['label']: r for r in rows}
    if len(rows) != 4 or set(by_slot) != set(SLOTS) or set(masks) != set(SLOTS):
        raise ValueError('Expected one mask and evidence row per slot A–D')
    low, high = np.percentile(image, (1, 99))
    grey = np.clip((image.astype(float) - low) / max(1., high - low), 0., 1.)
    vacuum = vacuum_statistics(image, masks)
    blends, deviations, peers = [], [], []
    for slot in SLOTS:
        row = by_slot[slot]
        sd = vacuum[slot]['sd']
        if sd is None:
            raise ValueError(f'{slot} has no vacuum pixels')
        jump = alignment(grey, masks[slot])
        contrast = row['contrast']
        blends.append(contrast if jump is None else (contrast + jump) / 2)
        deviations.append(sd)
        peers.append(row['peer'])
    areas = [vacuum[s]['pixels']/image.size for s in SLOTS] if trials else None
    return combine(blends, deviations, peers, areas=areas)


def checked_scores(image, masks, case, *, trials=False):
    """Reject a mismatched base run before mixing saved and native measurements."""
    if image.dtype.kind != 'u' or image.itemsize not in (1, 2):
        raise ValueError('Expected an unsigned 8-bit or 16-bit SEM')
    fresh, heat = rank_masks(image, [masks[s] for s in SLOTS])
    evidence = {row['label']: row for row in fresh}
    if abs(float(heat.mean()) - case['mean']) > 1e-9:
        raise ValueError('Disagreement differs from the base run')
    for row in case['rows']:
        if row['bits'] != image.itemsize * 8:
            raise ValueError('Bit depth differs from the base run')
        for field in ('contrast', 'peer', 'lamella_px', 'defect_px'):
            value = evidence[row['label']][field]
            if not math.isclose(value, row[field], rel_tol=0., abs_tol=1e-12):
                raise ValueError(f"{row['label']} {field} differs from the base run")
    return score_case(image, masks, fresh, trials=trials)


def make_bundle(root, catalog, target):
    """Generate an opt-in schema-1 bundle. Publish only after every case succeeds."""
    meta = catalog['experiment']
    if not catalog['runs'] or meta['base_run_id'] != meta['run_id']:
        raise ValueError('Research scoring requires a base run without additional imports')
    if target.exists():
        raise FileExistsError(target)
    root = root.resolve()
    index = manifest(root)
    if sha(root/'data.csv') != meta['inputs']['data.csv']:
        raise ValueError('Manifest differs from the base run')
    before = fingerprint(root, index)
    tables = {name: [] for name in METHODS}
    for n, case in enumerate(catalog['runs']['score'], 1):
        ident = case['id']
        try:
            image, masks = load_case(root, index[ident])
            values = checked_scores(image, masks, case)
        except ValueError as exc:
            raise ValueError(f'{ident} · {exc}') from exc
        for name, scores in zip(METHODS, values):
            tables[name].extend(dict(image_id=ident, label=s, value=float(v))
                                for s, v in zip(SLOTS, scores))
        if n % 20 == 0 or n == len(index):
            print(f'Research scoring {n}/{len(index)}', flush=True)
    if fingerprint(root, manifest(root)) != before:
        raise ValueError('Inputs changed during research scoring')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp)/'bundle'
        folder.mkdir()
        signals = []
        version = '19c85b6-' + sha(Path(__file__))[:10]
        for key, (name, description) in METHODS.items():
            filename = key + '.csv'
            write_csv(folder/filename, tables[key])
            signals.append(dict(id=key, name=name, description=description, kind='method',
                                version=version, direction='higher', file=filename))
        write_json(folder/'methods.json', dict(schema=1, base_run_id=meta['base_run_id'],
                                              signals=signals))
        folder.rename(target)
