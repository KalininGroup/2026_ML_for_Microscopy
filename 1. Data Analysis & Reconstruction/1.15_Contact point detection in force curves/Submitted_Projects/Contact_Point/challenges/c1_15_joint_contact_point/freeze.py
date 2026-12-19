"""Puts single trainings together into ensembles and sets the limit for a refusal on curves like those of the training (seed 777), as our colleague does for his networks. Nothing here looks at a test curve.
Usage: python freeze.py waves.npz leftover.npz FOLDER NAME=a.pt,b.pt,c.pt [NAME=...]   writes FOLDER/NAME.pt and FOLDER/limits.json"""
import json, os, sys, torch, contestants as c, network

if __name__ == '__main__':
    waves, left, folder, *sets = sys.argv[1:]; dv = 'cuda' if torch.cuda.is_available() else 'cpu'; f = folder + '/limits.json'; out = json.load(open(f)) if os.path.exists(f) else {}
    for s in sets:
        name, files = s.split('='); m = [torch.load(os.path.join(folder, q), map_location='cpu') for q in files.split(',')]; p = '%s/%s.pt' % (folder, name); torch.save(dict(members=[w for q in m for w in q['members']], ch=m[0]['ch'], args=[q.get('args') for q in m]), p)
        out[name + '.pt'] = r = c.threshold(network.load(p, dv), (waves, left)); print(name, len(m), 'nets', {k: v if isinstance(v, list) else round(v, 3) for k, v in r.items()}, flush=True)
    json.dump(out, open(f, 'w'), indent=1)
