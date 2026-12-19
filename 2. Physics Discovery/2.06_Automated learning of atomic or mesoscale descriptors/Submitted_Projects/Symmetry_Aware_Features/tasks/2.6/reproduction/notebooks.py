"""Load selected pinned notebook definitions without executing training/demo cells."""
import ast
import itertools
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
def definitions(filename, cells, assignments):
    scope = dict(globals())
    for i in cells:
        source = ''.join(json.loads((ROOT/'inputs'/filename).read_text())['cells'][i]['source'])
        tree = ast.parse(source)
        tree.body = [s for s in tree.body if isinstance(s,(ast.FunctionDef,ast.ClassDef)) or
                     (isinstance(s,ast.Assign) and ast.unparse(s.targets[0]) in assignments)]
        exec(compile(tree, filename, 'exec'),scope)
    return scope

def temporal():
    return definitions('spatiotemporal_descriptor_challenge.ipynb',[3,7,9,12,14,16,18],
        {'PARAMS','(BULK, REST, NUC, MOVE, MERGE, COLLAPSE)','EVENTS','EIGHT','FRAMES'})

def spatial():
    s = definitions('IMC21.ipynb',[5,7,9,12],set())
    s['physics_codebook']=[(c,n) for c in (0,1) for n in sorted({s['canonical_config'](c,v)[1] for v in itertools.product((0,1), repeat=4)})]
    s['code_to_index']={v:i for i,v in enumerate(s['physics_codebook'])}
    return s
