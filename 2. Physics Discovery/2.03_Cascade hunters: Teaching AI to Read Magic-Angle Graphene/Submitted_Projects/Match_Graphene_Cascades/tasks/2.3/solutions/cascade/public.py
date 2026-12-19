"""Reattach IDs and score only after blind prediction."""
import csv
import json
import subprocess
import sys
from collections import Counter
import numpy as np
from library import HERE, PARAM, check, verify, open_bank

ORIGINAL = json.loads(verify(HERE / 'original.json',
    '4e650e48a563316ef61bfb26248b0c9c14820519d433a5de1e1ab6de8931c712').read_text())


DEV = 'pseudo/dev/'
IDS = {p.split('/')[2] for p in ORIGINAL if p.endswith('/meta.json')}
UNITS = dict(bias='mV', gate='V', didv='nS', current='nA')
WEIGHTS = dict(easy=1, medium=2, hard=3)


def roster(ids):
    check(len(ids) == len(IDS) == 60 and set(ids) == IDS, 'Missing, duplicate or replacement ID')


def table(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    roster([r['id'] for r in rows])
    return {r['id']: r for r in rows}


def compare(dtheta, deps, dw):
    return dict(exact=max(dtheta, deps, dw) < 1e-6,
                near=dtheta <= .021 and deps <= 1.0001 and dw < 1e-6)


def evaluate(root, out, bank, decisions):
    verify(HERE / 'vendor/score.py', '23ff1de9900e4084bd5418afbeae2e82333e5be09e86cc53532c85767b1205b7')
    from vendor.score import score
    truth = table(verify(root / DEV / 'answers.csv', ORIGINAL[DEV + 'answers.csv']))
    sub = table(out / 'predictions.csv')
    check(Counter(a['level'] for a in truth.values()) == dict.fromkeys(WEIGHTS, 20), 'Balance')
    cases = []
    for pid, row in sub.items():
        a = truth[pid]
        meta = json.loads(verify(root / DEV / pid / 'meta.json', ORIGINAL[DEV + pid + '/meta.json']).read_text())
        check(meta['id'] == pid and meta['level'] == a['level'] and meta['units'] == UNITS
              and meta['nominal_gate_calibration'] == dict(V_cnp=0, dV_per_nu=9.5), pid)
        choice = decisions[pid]['choice']
        for values, k in [(row, choice), (a, a['cascade'])]:
            check(all(float(values[f]) == bank[k][f] for f in PARAM), 'Units or parameter mismatch')
        dt, de, dw = [abs(float(row[f]) - float(a[f])) for f in PARAM]
        cases.append(dict(id=pid, level=a['level'], choice=choice, target=a['cascade'],
                          dtheta_deg=dt, deps=de, dw0w1=dw, **compare(dt, de, dw)))
    official = score(sub, truth)
    for level in WEIGHTS:
        for metric in ('near', 'exact'):
            count = sum(r[metric] for r in cases if r['level'] == level)
            check(official[level][metric] == count / 20 and official[level]['missing'] == 0, metric)
    weighted = sum(WEIGHTS[r['level']] * r['near'] for r in cases)
    check(abs(official['overall'] - weighted / 120) < 1e-12, 'Weighted score')
    result = dict(organizer=official, weighted=weighted, possible=120,
                  exact=sum(r['exact'] for r in cases), n=len(cases), cases=cases)
    (out / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    check(weighted == 120 and result['exact'] == 60, 'Public replay regression')


def run(root, out, mode, reverse):
    directory = root / 'theory/ipt'
    bank = open_bank(directory)
    ids = sorted((p.name for p in (root / DEV).iterdir() if p.is_dir()), reverse=reverse)
    roster(ids)
    cmd = [sys.executable, '-Bs', str(HERE / 'blind.py'), mode, str(directory), str(len(ids))]
    decisions = {}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        for pid in ids:
            for field in ('didv', 'gate', 'bias'):
                rel = f'{DEV}{pid}/{field}.npy'
                packet = verify(root / rel, ORIGINAL[rel]).read_bytes()
                worker.stdin.write(len(packet).to_bytes(8, "little") + packet)
            worker.stdin.flush()
            decisions[pid] = json.loads(worker.stdout.readline())
        worker.stdin.close()
        check(worker.wait() == 0, 'Worker failed')
    ordered = {pid: decisions[pid] for pid in sorted(ids)}
    (out / 'diagnostics.json').write_text(json.dumps(ordered, allow_nan=False))
    with (out / 'predictions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=('id', *PARAM), extrasaction='ignore')
        writer.writeheader()
        for pid, d in ordered.items():
            writer.writerow(dict(id=pid, **bank[d['choice']]))
    evaluate(root, out, bank, ordered)
