"""Verify the 15 organizer files against the md5 digests of Zenodo record 24968106 and record their roles.
Sources are opened read-only and never modified."""
import sys, os, hashlib
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plb
rows, ok = [], True
for name, want in plb.ZENODO_MD5.items():
    p = plb.source_path(name)
    got = plb.md5(p)
    ok &= got == want
    rows.append(dict(name=name, path=str(p), bytes=os.path.getsize(p), md5=got, md5_matches_zenodo=got == want, role=plb.ROLES[name]))
    print(f"{'OK ' if got == want else 'BAD'} {name:36s} {os.path.getsize(p):>14d} {got}", flush=True)
plb.dump(dict(record=24968106, files=rows), plb.OUT / 'inputs_manifest.json')
sys.exit(0 if ok else 1)
