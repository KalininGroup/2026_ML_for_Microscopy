"""Replay a fixed policy using only the descriptor of the frame just requested."""
import numpy as np
from controller import control

class Exit(Exception):pass

def replay(table,start,cap,arm,models,seed=0):
    m=len(table)//2
    z,x,y=start
    path=[]
    rim=0
    dist=[0,0,0]
    def frame():
        a=table[z+m,x+m,y+m].copy()
        a.flags.writeable=False
        return a
    def request(d):
        nonlocal z,x,y,rim
        assert len(path)<cap-1 and 0<max(map(abs,d))<=2
        if arm.endswith('_axis'):assert sum(i!=0 for i in d)==1
        z+=d[0];x+=d[1];y+=d[2]
        path.append(d)
        for k,r in enumerate(d):dist[k]+=abs(r)
        edge=max(abs(z),abs(x),abs(y))
        if edge>m:raise Exit()
        rim+=edge>m-2
        return frame()
    try:
        # Copy isolated frame features into a read-only vector. Never pass table metadata.
        reason=control(frame(),request,cap,arm,models,seed)
        outcome='success' if z==x==y==0 else 'wrong_stop'
    except Exit:
        reason='exit'
        outcome='left_area'
    return dict(outcome=outcome,reason=reason,requests=len(path)+1,
                acquired=len(path)+1-int(outcome=='left_area'),synthetic=rim,
                final_error=abs(z)+abs(x)+abs(y),travel_z=dist[0],travel_x=dist[1],
                travel_y=dist[2],joint_commands=sum(sum(v!=0 for v in d)>1 for d in path)),path

def encode(path):
    return bytes((z+2)*25+(x+2)*5+(y+2) for z,x,y in path).hex()

def decode(text):
    return [(v//25-2,v//5%5-2,v%5-2) for v in bytes.fromhex(text)]

