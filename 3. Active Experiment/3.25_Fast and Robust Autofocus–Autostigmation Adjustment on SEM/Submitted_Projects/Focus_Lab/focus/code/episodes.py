from signals import DATA
import csv


def cases(v):
    with (DATA/'starts.csv').open()as f:
        return [tuple(int(r[c]) for c in ('z','x','y')) for r in csv.DictReader(f) if r['volume']==v]
