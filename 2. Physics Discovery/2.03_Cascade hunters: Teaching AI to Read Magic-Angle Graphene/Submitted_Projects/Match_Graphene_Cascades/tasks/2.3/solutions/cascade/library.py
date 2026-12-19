"""Read only original, byte-identified IPT spectra, following the starter's mirroring."""
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
PARAM = ('theta', 'eps', 'w0w1')


def check(ok, why):
    if not ok:
        raise ValueError(why)


def verify(path, digest):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f'Changed file {path}')
    return path


IPT = json.loads(verify(HERE / 'ipt.json',
    '26f4efdc170dca27e6b64944d215a9f112ed9c7e929e6e03d7d9d433f4cab90a').read_text())


def open_bank(root):
    global directory, bank
    directory = root
    with verify(root / 'index.csv', IPT['theory/ipt/index.csv']).open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for field in PARAM + ('xi_nm', 'T_K'):
            row[field] = float(row[field])
    bank = {r['name']: r for r in rows}
    check(len(bank) == len(rows) == 86, 'Incomplete bank')
    return bank


def theory_index():
    return list(bank.values())


def load_theory(name):
    row = bank[name]
    path = verify(directory / (name + '.npz'), IPT[f'theory/ipt/{name}.npz'])
    with np.load(path, allow_pickle=False) as f:
        params = json.loads(str(f['params_json']))
        check(all(params['point'][k] == row[k] for k in PARAM + ('xi_nm',))
              and 'energies meV' in params['units'] and np.isclose(f['T_K'], row['T_K']), name)
        w, nu = f['w'], np.round(f['nu'], 2)
        check(np.allclose(w, -w[::-1]) and np.all(np.diff(nu) > 0), name)
        neg = nu > 1e-9

        def mirror(key):
            a = f[key].astype(float)
            check(a.shape == (len(nu), len(w)) and np.isfinite(a).all(), key)
            return np.concatenate([a[neg][::-1, ::-1], a])

        return SimpleNamespace(w=w, nu=np.concatenate([-nu[neg][::-1], nu]),
                               Af=mirror('A_f'), Ac=mirror('A_c'))
