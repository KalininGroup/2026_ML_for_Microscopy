"""Controller interface receives no ground truth, stage state, filename, absolute setting or label."""
from collections import Counter
import numpy as np
from focus_first import tune_focus,anis
class Trace:
    __array_priority__=1000
    def __init__(self,matrix):
        self.matrix=matrix;self.outputs=[]
    def __rmatmul__(self,delta):
        q=delta@self.matrix
        self.outputs.append(q.tolist())
        return q
def measure_map(first,buy,base):
    # Finite difference using changes in the focus response to known relative +X and +Y.
    readings=[first]
    for command in [(1,0,0),(0,1,0),(-1,0,0),(0,0,1),(1,0,0),(0,0,-1),(0,-1,0),(-1,0,0)]:
        readings.append(buy(command))
    u=[anis(s) for s in readings]
    origin=u[1]-u[0]
    x=u[2]-u[3]
    xy=u[5]-u[4]
    # Corrections should undo excess positive offset. Normalization preserves sign.
    J=np.column_stack([origin-x,x-xy])
    for j in (0,1):
        n=np.linalg.norm(J[:,j])
        J[:,j]=J[:,j]/n if n>1e-12 else base[:,j]
    return J,readings[-1]
def baseline(first,buy,net,mat,rule,out,cap):
    info=Counter()
    tune_focus(first,buy,cap,rule,net,mat,None,info)
def policy(first,buy,net,mat,rule,out,cap):
    info=Counter();paid=0
    if rule=='flip':
        mat[:,1]*=-1
    if rule in ('auto','sham','negated'):
        m,first=measure_map(first,buy,mat);paid=8
        if rule=='auto':mat=m
        if rule=='negated':mat=-m
    trace=Trace(mat)
    tune_focus(first,buy,cap-paid,'plain' if rule=='plain' else 'agreement',net,trace,None,info)
    out.update(paid=paid,matrix=mat.tolist(),cue=trace.outputs)

