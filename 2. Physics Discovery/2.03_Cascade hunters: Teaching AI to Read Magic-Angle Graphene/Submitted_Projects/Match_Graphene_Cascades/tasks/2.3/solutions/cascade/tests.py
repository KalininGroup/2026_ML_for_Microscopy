"""Small deterministic contract tests, plus optional checks of saved outputs."""
import argparse
import ast
import json
from pathlib import Path
import numpy as np
from public import compare, roster, table, IDS
from library import HERE, check, verify
from blind import validate
from matcher import shapes, sample, mse_table
from real import TRAIN, U, FILES
from vendor.score import score


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f'Accepted invalid input to {fn.__name__}')


def tests():
    ids = sorted(IDS)
    roster(ids)
    reject(roster, ids[:-1])
    reject(roster, ids[:-1]+[ids[0]])
    reject(roster, ids[:-1]+['new'])
    reject(verify, HERE/'original.json', '0'*64)
    for dt, de, dw, exact, near in [(0,0,0,1,1), (.021,1.0001,0,0,1), (.02101,0,0,0,0),
                                     (0,1.00011,0,0,0), (0,0,1e-6,0,0), (1e-6,0,0,0,1)]:
        row = dict(theta=dt, eps=de, w0w1=dw)
        ref = dict(level='hard', theta=0, eps=0, w0w1=0)
        org = score({'a': row}, {'a': ref})['hard']
        assert org['near'] == near and org['exact'] == exact
        assert compare(dt,de,dw) == dict(exact=exact,near=near)
    # This matcher has no observation loader or case identifiers.
    tree = ast.parse((HERE/'matcher.py').read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in {'open','id','pid','path','answers','level'}
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not any(token in node.value for token in ('pe_', 'answers.csv', 'meta.json'))
    rng = np.random.default_rng(23)
    v = np.arange(-6,7,dtype=float)
    x = 1+rng.random((5,13))
    gain = np.exp(rng.normal(size=(5,1))+.02*v)
    np.testing.assert_allclose(shapes(x,v), shapes(gain*x,v), atol=1e-6)
    points = rng.uniform(-5.9,5.9,(4,5,9))
    expected = [[np.interp(p,v,z) for p,z in zip(batch,x)] for batch in points]
    np.testing.assert_allclose(sample(x,v,points), expected, atol=1e-10)
    a, b = rng.normal(size=(4,9,13)), rng.normal(size=(7,8,13))
    np.testing.assert_allclose(mse_table(a,b), ((b[:,:,None,None,:]-a)**2).mean(-1), atol=1e-12)
    gate = np.arange(5.)
    validate(x.T,gate,v)
    reject(validate,x,gate,v)
    reject(validate,x.T,gate[::-1],v)
    x[0,0] = np.nan
    reject(validate,x.T,gate,v)
    assert not TRAIN[abs(U)<=1].any() and TRAIN.sum()==16
    print('PASS roster, integrity, organizer boundaries, matcher interface, spectral math, axes and fit split')


def audit(out):
    for mode in ('full','fixed'):
        d = out / mode
        report = json.loads((d/'metrics.json').read_text())
        assert (report['weighted'],report['exact'],report['n']) == (120,60,60)
        roster([c['id'] for c in report['cases']])
        details = json.loads((d/'diagnostics.json').read_text())
        roster(list(details))
        table(d/'predictions.csv')
        for c in report['cases']:
            fit = details[c['id']]
            assert c['near'] and c['exact'] and c['choice'] == fit['choice'] == c['target']
            assert len(fit['coarse']) == 86 and len(fit['loss']) == 8
            if mode == 'fixed':
                assert all(x['offset'] == x['drift'] == 0 for x in fit['fit'].values())
    assert (out/'fixed/predictions.csv').read_bytes() == (out/'full/predictions.csv').read_bytes()
    data = json.loads((out/'real/real.json').read_text())
    assert set(data['rows']) == set(FILES)
    target = np.array(data['target_nu'])
    energy = np.array(data['energy_meV'])
    for r in data['rows'].values():
        assert len(r['fit_columns']) == 16 and len(r['check_columns']) == 33
        assert len(set(r['fit_columns']+r['check_columns'])) == 49
        error = np.array(r['observed']) - np.array(r['predicted'])
        np.testing.assert_allclose(error,r['signed'],atol=5e-7)
        assert error.shape == (33,29)
        for key,z in [('all_all',error),('center_low',error[abs(target)<=1][:,abs(energy)<=8])]:
            np.testing.assert_allclose(np.sqrt(np.mean(z**2)), r['rms'][key], rtol=1e-6)
            assert r['rms'][key] > data['historical_max'][key]
    for name in ('maps.png','failure.png'):
        assert (out/'real'/name).read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
    print('PASS saved choices, score counts, fixed shifts, gate separation, signed maps and discrepancy')


if __name__ == '__main__':
    check(__debug__, 'Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs', type=Path)
    args = parser.parse_args()
    tests()
    if args.outputs:
        audit(args.outputs)
