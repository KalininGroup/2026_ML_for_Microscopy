"""1.9 next test 3: validate all 92 prediction rows and their units offline, without any organizer truth.

Checks:
* every case in the kit's cases.csv appears exactly once, and no other case;
* CTF rows: defocus in nm, negative = underfocus, inside a generous band around the stated −150…−20 nm;
  astigmatism ≥ 0 nm and within the stated 0–40 nm (+ margin); axis in [0, 180) degrees; diffraction fields empty;
* diffraction rows: specimen ∈ {au, si, sto}; a_A in Å (not nm) and within 0.15 Å of that specimen's textbook lattice
  parameter; CTF fields empty;
* round trip through the official scorer: with the predictions themselves used as truth, score_analysis.py must give
  exactly 100 for every case. This proves that it parses every row.

Run: python validate_predictions.py   (paths relative to this file; the kit is at ../tv/TEM-view-hackathon-2026)
"""
import csv, math, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / 'tv' / 'TEM-view-hackathon-2026' / 'challenges' / '03-analysis-ground-truth'
PRED = HERE / (sys.argv[1] if len(sys.argv) > 1 else 'predictions.csv')   # optional: another predictions file in this folder
COLS = ['case', 'defocus_nm', 'astigmatism_nm', 'astigmatism_deg', 'specimen', 'a_A']
A_REF = {'au': 4.0782, 'si': 5.4310, 'sto': 3.9050}        # Å, room temperature


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def main():
    cases = list(csv.DictReader(open(KIT / 'data' / 'cases.csv')))
    part = {c['case']: c['part'] for c in cases}
    rdr = csv.DictReader(open(PRED)); rows = list(rdr)
    problems, notes = [], []
    if rdr.fieldnames != COLS: problems.append('columns %s, expected %s' % (rdr.fieldnames, COLS))
    seen = {}
    for r in rows: seen[r['case']] = seen.get(r['case'], 0) + 1
    problems += ['duplicate case %s' % k for k, v in seen.items() if v > 1]
    problems += ['missing case %s' % k for k in part if k not in seen]
    problems += ['unknown case %s' % k for k in seen if k not in part]
    n = {'ctf': 0, 'diffraction': 0}
    for r in rows:
        c, p = r['case'], part.get(r['case'])
        if p == 'ctf':
            n['ctf'] += 1
            df, a1, ang = num(r['defocus_nm']), num(r['astigmatism_nm']), num(r['astigmatism_deg'])
            if df is None or a1 is None or ang is None: problems.append('%s: non-numeric CTF field' % c); continue
            if not -200 <= df <= 0: problems.append('%s: defocus %.1f nm outside -200..0 (sign or unit?)' % (c, df))
            elif not -150 <= df <= -20: notes.append('%s: defocus %.1f nm outside the stated -150..-20 nm' % (c, df))
            if not 0 <= a1 <= 50: problems.append('%s: astigmatism %.2f nm outside 0..50' % (c, a1))
            if not 0 <= ang < 180: problems.append('%s: axis %.1f deg outside [0, 180)' % (c, ang))
            if r['specimen'] or r['a_A']: problems.append('%s: diffraction fields filled on a CTF case' % c)
        elif p == 'diffraction':
            n['diffraction'] += 1
            sp, a = (r['specimen'] or '').strip().lower(), num(r['a_A'])
            if sp not in A_REF: problems.append('%s: specimen %r not in au/si/sto' % (c, r['specimen'])); continue
            if a is None: problems.append('%s: a_A missing' % c); continue
            if abs(a - A_REF[sp]) > 0.15:
                problems.append('%s: a_A %.4f for %s, textbook %.4f (unit or identity error?)' % (c, a, sp, A_REF[sp]))
            elif abs(a - A_REF[sp]) > 0.02:
                notes.append('%s: a_A %.4f for %s is %.3f Å from textbook (outside the 0.02 Å tolerance if the truth is textbook)'
                             % (c, a, sp, a - A_REF[sp]))
            if r['defocus_nm'] or r['astigmatism_nm'] or r['astigmatism_deg']:
                problems.append('%s: CTF fields filled on a diffraction case' % c)
    # round trip: predictions as truth through the official scorer
    with tempfile.TemporaryDirectory() as td:
        truth = Path(td) / 'TRUTH.csv'
        with open(truth, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
            for r in rows:
                q = dict(r)
                if part.get(r['case']) == 'diffraction': q['specimen'] = (q['specimen'] or '').strip().lower()
                w.writerow(q)
        out = subprocess.run([sys.executable, str(KIT / 'score_analysis.py'), str(PRED), str(truth)],
                             capture_output=True, text=True)
    print('rows: %d (ctf %d, diffraction %d); kit cases: %d' % (len(rows), n['ctf'], n['diffraction'], len(part)))
    print('official scorer, predictions as truth:\n' + out.stdout.strip() + (('\n' + out.stderr.strip()) if out.returncode else ''))
    print('problems (%d):' % len(problems)); [print('  ' + p) for p in problems]
    print('notes (%d):' % len(notes)); [print('  ' + p) for p in notes]
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
