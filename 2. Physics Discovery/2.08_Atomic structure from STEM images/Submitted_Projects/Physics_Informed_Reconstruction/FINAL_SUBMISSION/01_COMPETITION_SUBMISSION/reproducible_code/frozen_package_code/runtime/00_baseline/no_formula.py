# Standalone image-only control. Only stripped front-end output and training statistics are provided.
import json,csv,numpy as np
from pathlib import Path
Z={int(r['Z']):r['element'] for r in csv.DictReader(open('data/element_properties_complete.csv'))};z={e:k for k,e in Z.items()}
lib=json.load(open('lib.json'));ref=np.median([max(z[e] for e in a['names']) for a in lib.values()])
out={}
for t,r in json.load(open('anonymous_front.json')).items():
 w=np.array(r['weights']);symbols=[Z[min(Z,key=lambda k:abs(k-ref*max(0,b)**(1/1.8)))] for b in w]
 out[t]=dict(L=r['L'],uv=r['uv'],symbols=symbols)
json.dump(out,open('no_formula_predictions.json','w'))
