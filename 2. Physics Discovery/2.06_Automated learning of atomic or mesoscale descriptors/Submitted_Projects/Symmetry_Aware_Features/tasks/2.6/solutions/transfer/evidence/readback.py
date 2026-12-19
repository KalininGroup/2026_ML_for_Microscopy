"""Audit packaged predictions without simulation, third-party packages or training."""
from pathlib import Path
import hashlib, json, sys

root=Path(__file__).resolve().parent
sys.path.insert(0, str(root/'problems/ising'))
from score import check


def verify(file):
    obj=json.loads(file.read_text())
    out=check([obj['panel'],obj['calls']])
    for name,p in obj['counts'].items():
        keys=sorted(k for k in obj['calls'] if k.endswith('/'+name))
        classes=4 if name=='cv' else 3
        matrix=[[0]*classes for _ in range(classes)]
        for k in keys:
            wrong=[]
            for i,c in enumerate(obj['calls'][k][0]):
                matrix[i//60][int(c)]+=1
                if int(c)!=i//60:
                    wrong.append(i)
            assert wrong==p['failures'][k.split('/')[0]]
        assert p['confusion']==matrix
        assert p['by_seed']==[out['instances'][k] for k in keys]
        assert p['errors']==sum(p['by_seed'])
        assert sum(p['changes'])==sum(out['instances'][k+'/changes'] for k in keys)
    print(file.name,'ordinary',obj['counts']['cv']['errors'],'minus',obj['counts']['minus']['errors'],
          'plus',obj['counts']['plus']['errors'],'transfer',out['score'])


if __name__=='__main__':
    if len(sys.argv)>1:
        for path in sys.argv[1:]:
            verify(Path(path))
    else:
        for line in (root.parent/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert hashlib.sha256((root.parent/f).read_bytes()).hexdigest()==h,f
        for file in sorted(root.glob('[AB]-[0-9][0-9]-*.json')):
            verify(file)
