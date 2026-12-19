"""One arm on a single panel. No score-dependent choices."""
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from fixtures import seeds, digest
from encoder import fit
from learned import OFFSETS

clock = time.perf_counter
METHODS = ['radial_original', 'radial_mid', 'learned_original', 'learned_mid',
           'physics_logit', 'learned_linear', 'radial_linear']


def views(x):
    return [np.rot90(z, i, (1, 2)) for z in (x, x[:,:,::-1]) for i in range(4)] + [
        np.roll(z, (7,11), (1,2)) for z in (np.rot90(x, 1, (1,2)), x)]


def benchmark(directory, panel, hashes, method):
    y = np.repeat(np.arange(4), 60)
    fits, calls, diagnostics = [], {}, []
    totals = dict(fit=0., encode=0., predict=0.)
    for seed in seeds(panel):
        raw = np.load(directory / f'{seed}.npy', allow_pickle=False)
        assert hashes[seed] == digest(raw)
        x = raw.astype(np.float32)
        cv = StratifiedKFold(5, shuffle=True, random_state=42).split(x[:240], y)
        ordinary = np.full((10, 240), -1)
        for fold, (train, test) in enumerate([*cv, (np.arange(180), np.arange(240,600))]):
            assert not np.intersect1d(train, test).size
            before = clock()
            enc, rule, f = fit(method, x[train], y[train])
            duration = clock() - before
            totals['fit'] += duration
            record = dict(seed=seed, fold=fold, seconds=duration, train_features=digest(f),
                          train=train.tolist(), classes=list(map(int, rule.classes_ if hasattr(rule,'classes_') else rule.classes)))
            if hasattr(enc, 'active'):
                record.update(active=[OFFSETS[i] for i in enc.active], strength=enc.strength.tolist())
            if hasattr(rule, 'edges'):
                record.update(edges=rule.edges)
            fits.append(record)
            sets = [('cv',test)] if fold < 5 else [('minus', test[:180]), ('plus', test[180:])]
            for condition, idx in sets:
                v = np.ascontiguousarray(np.concatenate(views(x[idx])))
                start = clock()
                z = enc.transform(v)
                extracted = clock()
                pred = rule.predict(z).reshape(10, -1)
                done = clock()
                totals['encode'] += extracted-start
                totals['predict'] += done-extracted
                z = z.reshape(10, len(idx), -1)
                assert np.isfinite(z).all() and z.shape[2] == f.shape[1]
                delta = np.max(abs(z[1:] - z[0]), axis=2)
                diagnostics.append(dict(seed=seed, fold=fold, condition=condition, test=idx.tolist(),
                                        encode_s=extracted-start, predict_s=done-extracted,
                                        features=digest(z), drift_max=delta.max(1).tolist(),
                                        drift_count=(delta>1e-8).sum(1).tolist()))
                if fold < 5:
                    assert (ordinary[:,idx] == -1).all()
                    ordinary[:,idx] = pred
                else:
                    calls[f'{seed}/{condition}'] = [''.join(map(str,row)) for row in pred]
        assert (ordinary >= 0).all()
        calls[f'{seed}/cv'] = [''.join(map(str,row)) for row in ordinary]
    return dict(method=method, panel=panel, calls=calls, fits=fits, diagnostics=diagnostics, seconds=totals)
