"""Internal trace for the current HTTP session only."""
import json, hashlib, time
from ..design import peak_mib, EXPECTED
from pathlib import Path
import numpy as np
from .protocol import L,D,PARAMS,BUDGET,design,save

class Record:
    def __init__(self,device,folder):
        self.dev=device;self.folder=Path(folder)
        self.folder.mkdir(exist_ok=True,parents=True)
        self.actions=[]
        self.dev.reset()
        st=self.dev.state()
        if st['acquisitions'] != 0 or st['level'] != 'L2': raise ValueError('invalid L2 pass start')
        nam=self.dev.hidden_parameters()
        if {(n,k) for n,lst in nam.items() for k in lst} != EXPECTED: raise ValueError('invalid L2 parameter set')
        save(self.folder/'public.json',self.dev.nominal())
        self.n=0;self.dose=None;self.current=None
        self.cmd=[1.]*len(L)
        self.branch=[0]*len(L)
        self.dip=[[0.,0.] for d in D]
        self.sample=True
        self.log=(self.folder/'trace.jsonl').open('x')
    def move(self,i,x):
        self.dev.set_lens(L[i],x)
        self.actions.append(['l',i,x])
        if x!=self.cmd[i]:self.branch[i]=1 if x>self.cmd[i] else -1
        self.cmd[i]=x
    def observe(self,q):
        for i,(x,sign) in enumerate(zip(q['lens'],q['branch'])):
            if self.cmd[i]==x and self.branch[i]==sign:continue
            if (x-self.cmd[i])*sign<=0.:self.move(i,x-sign*min(.05,(x if sign==1 else 2-x)/2))
            self.move(i,x)
        assert self.branch==q['branch']
        for i,xy in enumerate(q['dipole']):
            if xy!=self.dip[i]:
                self.dev.set_deflector(D[i],*xy)
                self.actions.append(['d',i,*xy])
                self.dip[i]=xy
        if self.sample!=q['specimen']:
            self.dev.set_specimen(q['specimen'])
            self.actions.append(['s',q['specimen']])
            self.sample=q['specimen']
        st=self.dev.state()
        assert self.n==st['acquisitions'] and st['specimen_in']==self.sample and self.n<BUDGET
        assert all(st['lens'][n]==self.cmd[i] for i,n in enumerate(L))
        assert all(list(st['deflector'][n])==self.dip[i] for i,n in enumerate(D))
        current=self.current if q['tag'] in ('width','width2','width2_echo') else self.dose
        ex=q['ex'] or min(1., q['k']*1.e3*1.602176634e-19/current)
        start=time.monotonic();self.n+=1
        attempt={**q,'i':self.n,'exposure':ex,'actions':self.actions}
        with (self.folder/'attempts.jsonl').open('a') as f:f.write(json.dumps(attempt,separators=(',',':'))+'\n')
        shot=self.dev.acquire(exposure_s=ex,binning=q['bin'])
        assert self.dev.state()['acquisitions']==self.n
        img=shot['image'];self.current=shot['beam_current_A']
        if q['tag']=='dose':self.dose=self.current
        flat=np.flatnonzero(img).astype(np.uint32)
        counts=img.ravel()[flat]
        np.savez_compressed(self.folder/('%04d.npz'%self.n),pix=flat,w=counts)
        info=dict(**attempt,current=self.current,px=shot['pixel_size_m'],electrons=shot['electrons'],
                  counts=int(counts.sum()),seconds=time.monotonic()-start,rss_mib=peak_mib(),
                  sha256=hashlib.sha256(memoryview(img)).hexdigest())
        self.log.write(json.dumps(info,separators=(',',':'))+'\n');self.log.flush();self.actions=[]
        if self.n%10==0 or self.n<=2 or not len(flat):
            print(self.folder,self.n,q['tag'],round(info['seconds'],2),info['counts'],round(info['rss_mib']),flush=True)
    def finish(self,start):
        self.log.close()
        save(self.folder/'done.json',dict(acquisitions=self.n,elapsed=time.monotonic()-start,peak_mib=peak_mib()))
