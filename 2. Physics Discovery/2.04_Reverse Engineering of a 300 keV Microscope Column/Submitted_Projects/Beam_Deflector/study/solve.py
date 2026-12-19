"""ASTRA challenge 2.4. Organizer CLI adapted from the MLM3 public template.
Modified for a guarded L3 camera calibration, 15 December 2026.
Private post-checkpoint handling experiment, 16 December 2026. Not metered.
All inference uses the documented free lens controls and public design only.
"""
from __future__ import annotations
import argparse,os,sys,time,json,math,tempfile,hashlib
from urllib.parse import urlparse
from pathlib import Path
sys.dont_write_bytecode=True
PACKAGE=Path(__file__).resolve().parent
HERE=PACKAGE/'legacy'
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(PACKAGE))
for name in ('NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
COUNTS={'L1':19,'L2':38,'L3':102}
SIZES={'L1':18,'L2':33,'L3':52}
BUDGET=3000.
TIME_LIMIT_S=5400.
def prior_sigma(key,nom):
    return {'z_mm':2.,'half_width_mm':.15*nom.get('half_width_mm',1.),'gain':.05,
            'hysteresis':.002,'gain_mT_per_unit':.10*nom.get('gain_mT_per_unit',.1),'rotation_deg':5.}[key]
def cost(exposure_s,binning):
    return max(1,math.floor(exposure_s/5+1e-9))/math.sqrt(binning)
def setup():
    for name in ('EDMORE','MLM3'):
        if os.environ.get(name):
            p=Path(os.environ[name])
            if name=='MLM3':sys.path.insert(0,str(p))
            else:
                for f in ['vendor/emtwin','vendor/talos-twin','src']:sys.path.insert(0,str(p/f))
    for p in HERE.parents:
        if (p/'mlm3/column_oracle').is_dir():sys.path.insert(0,str(p))
        if (p/'vendor/talos-twin/tem_twin3').is_dir():
            for f in ['vendor/emtwin','vendor/talos-twin']:sys.path.insert(0,str(p/f))
def connect(a):
    setup()
    if a.local:
        if not 0<=a.seed<1000:raise ValueError('local practice only')
        try:from mlm3.column_oracle import ColumnOracle
        except ImportError:from tem_twin3.column_oracle import ColumnOracle
        return ColumnOracle(a.level,a.seed)
    try:from mlm3.column_oracle.client import ColumnClient
    except ImportError:from tem_twin3.column_oracle.client import ColumnClient
    url=urlparse(a.url)
    if url.scheme!='http' or not url.hostname or url.username or url.password or url.path not in ('','/') or url.query or url.fragment:
        raise ValueError('expected the official HTTP server origin')
    return ColumnClient(url.hostname,url.port or 8790,timeout=120.)
class Output:
    """Publish only complete valid JSONs. Never replace pre-existing or externally edited work."""
    def __init__(self,path):
        self.path=path
        self.previous=None
    def write(self,doc):
        raw=json.dumps(doc,indent=1,allow_nan=False).encode()+b'\n'
        with tempfile.NamedTemporaryFile(dir=self.path.parent,delete=False) as f:
            f.write(raw)
            tmp=Path(f.name)
        try:
            if self.previous is None:os.link(tmp,self.path)
            else:
                if self.path.is_symlink() or self.path.read_bytes()!=self.previous:raise FileExistsError('output changed during fitting')
                os.replace(tmp,self.path)
            self.previous=raw
        finally:tmp.unlink(missing_ok=True)
class Budget:
    """Match the published cost formula and reconcile each charge with the server when supplied."""
    def __init__(self,col,a):
        self.col=col;self.a=a;self.images=0;self.used=0.;self.verified=False
        self.fit_checkpoint=None
        self.outputs=Output(a.out)
        self.start=time.monotonic()
        info=col.state() if a.local else col.info()
        self.budget=min(BUDGET,a.budget,float(info['budget']) if info.get('budget') is not None else BUDGET)
        self.limit=min(TIME_LIMIT_S,a.time_limit,float(info.get('time_limit_s') or TIME_LIMIT_S)-float(info.get('elapsed_s',0)))
        if info.get('level',a.level)!=a.level or (info.get('seed') is not None and int(info['seed'])!=a.seed):
            raise ValueError('server level or seed mismatch')
        if info.get('acquisitions',0)!=0 or info.get('budget_used',0)!=0:raise ValueError('fresh simulator required')
        self.hidden=col.hidden_parameters();self.nom=col.nominal()
        if sum(len(p) for p in self.hidden.values())!=SIZES[a.level]:raise ValueError('unexpected parameter set')
        self.prior={e:{k:[self.nom[e].get(k,0.),prior_sigma(k,self.nom[e])] for k in keys} for e,keys in self.hidden.items()}
        self.save(self.prior)
    def age(self):return time.monotonic()-self.start
    def check(self):
        if self.age()+min(2.,self.limit*.05)>=self.limit:raise TimeoutError('time reserve reached')
    def save(self,est):
        if {e:sorted(keys) for e,keys in est.items()}!={e:sorted(keys) for e,keys in self.hidden.items()}:raise ValueError('parameter mismatch')
        labels={}
        for e,row in est.items():
            for k,(v,width) in row.items():
                if not math.isfinite(v) or not math.isfinite(width) or width<=0:raise ValueError('invalid estimate')
                ratio=width/prior_sigma(k,self.nom[e])
                labels[e+'.'+k]='well' if ratio<.1 else 'coarse' if ratio<.5 else 'not'
        self.outputs.write(dict(team=self.a.team,level=self.a.level,seed=self.a.seed,acquisitions=round(self.used,6),images=self.images,
            seconds=round(self.age(),2),estimates=est,identifiability=labels))
        # A successful fitted write is distinct from the per-image prior receipts.
        if self.a.level=='L3' and self.images==COUNTS['L3'] and est is not self.prior:
            self.fit_checkpoint=(self.images,self.used,self.outputs.previous)
    def nominal(self):return self.nom
    def state(self):return self.col.state()
    def set_lens(self,*args):self.check();return self.col.set_lens(*args)
    def set_deflector(self,*args):self.check();return self.col.set_deflector(*args)
    def set_specimen(self,*args):self.check();return self.col.set_specimen(*args)
    def acquire(self,exposure_s=.01,binning=8):
        self.check()
        charge=cost(exposure_s,binning)
        expected=self.used+charge
        if expected>self.budget+1e-9:raise RuntimeError('budget exhausted')
        shot=self.col.acquire(exposure_s=float(exposure_s),binning=int(binning))
        self.images+=1
        self.used=float(shot.get('budget_used',expected))
        self.verified|='budget_used' in shot
        self.save(self.prior)
        if not math.isclose(expected,self.used,abs_tol=1e-5) or not math.isclose(float(shot.get('cost',charge)),charge,abs_tol=1e-6):
            raise RuntimeError('server charge differs from expected cost')
        return shot
    def reconcile(self):
        info=self.col.state() if self.a.local else self.col.info()
        old=self.used
        self.images=int(info['acquisitions'])
        self.used=float(info.get('budget_used',old))
        self.verified|='budget_used' in info
        if not math.isclose(self.used,old,abs_tol=1.e-5):raise RuntimeError('inconsistent server meter')
def estimate(col):
    a=col.a
    if a.level!='L3':
        sys.path.insert(0,str(HERE/'benchmark24'))
        import entry_lower
        return entry_lower.solve(col,a.level,a.seed,a.team)['estimates']
    sys.path.insert(0,str(HERE/'level324'))
    import acquire3 as A
    from common import NOM,PUBLIC,official
    from design_policy import solve,calibrated
    from extra import safe_counts
    from correction import corrected
    if {e:sorted(v) for e,v in col.hidden.items()}!={e:sorted(v) for e,v in PUBLIC.items()}:raise ValueError('wrong schema')
    native=col.nominal()
    for e,m in NOM.items():
        for k,v in m.items():
            u=native[e][k]
            if u!=v and not (k=='peak_field_T_at_1' and abs(u-v)<1e-13):raise ValueError('unsupported nominal geometry')
    A.nom=native;A.counts=safe_counts
    frames=[]
    A.capture(col,A.schedule(),lambda j,r:frames.append(r))
    col.check()
    estimates,details=solve(frames,{'joint'})
    diag=details['joint']
    print('Joint fit',diag,file=sys.stderr)
    doc=calibrated(official(estimates['joint'],102,a.seed))
    if diag['source']=='ok':
        result,report=corrected(doc,frames)
        print('Scale correction',report,file=sys.stderr)
        doc=result['blend']
        # Checkpoint the unchanged L3 point fit before optional calibration.
        col.check()
        col.save(doc['estimates'])
        if col.limit-col.age()>=60.:
            try:
                import importlib.util
                adapter=PACKAGE/'guarded.py'
                if hashlib.sha256(adapter.read_bytes()).hexdigest()!='5e572360ac25c9216b53de373a71346965e502523927dc221683ac0636b2361f':
                    raise ValueError('changed optional calibration adapter')
                spec=importlib.util.spec_from_file_location('astra_guarded_l3',adapter)
                guarded=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(guarded)
                return guarded.promoted(doc,frames,A.schedule())
            except Exception as error:
                print('Retained original L3 prediction:',type(error).__name__,str(error),file=sys.stderr)
        else:
            print('Retained original L3 prediction: time reserve',file=sys.stderr)
    return doc['estimates']
def main(argv=None):
    if not __debug__:raise SystemExit('Use normal Python, without -O.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--level',required=True,choices=list(COUNTS))
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--url',default='http://127.0.0.1:8790')
    p.add_argument('--local',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--team',default='ASTRA')
    p.add_argument('--budget',type=float,default=BUDGET)
    p.add_argument('--time-limit',type=float,default=TIME_LIMIT_S)
    a=p.parse_args(argv)
    a.out=a.out or Path(f'{a.level}_{a.seed}.json')
    if a.seed<0 or (a.local and a.seed>=1000):p.error('local practice requires 0–999, server seeds must be nonnegative')
    if not a.team.strip() or not all(math.isfinite(v) and v>0 for v in [a.budget,a.time_limit]):p.error('invalid team or limits')
    if a.out.exists() or a.out.is_symlink() or not a.out.parent.is_dir():p.error('use a new output path')
    col=Budget(connect(a),a)
    try:
        if col.budget<COUNTS[a.level]*.5:raise RuntimeError('known schedule exceeds available budget')
        col.check()
        est=estimate(col)
        col.reconcile()
        if col.images!=COUNTS[a.level]:raise ValueError('unexpected exposure count')
        col.check()
        col.save(est)
    except Exception as exc:
        reconciled=True
        try:col.reconcile()
        except Exception:reconciled=False
        if col.fit_checkpoint is None:
            if col.age()<col.limit:col.save(col.prior)
            print('Fit failed before final output. Prior fallback expected.',repr(exc),file=sys.stderr)
            return 1
        # Do not overwrite a complete L3 checkpoint on an error after fitting.
        images,charge,record=col.fit_checkpoint
        path=col.outputs.path
        try:
            intact=(not path.is_symlink() and path.is_file() and
                    path.stat().st_size==len(record) and path.read_bytes()==record)
        except OSError:
            intact=False
        if not intact:
            note='The checkpoint is missing, changed or unreadable.'
        elif not reconciled:
            note='The checkpoint remains. The final meter could not be checked.'
        elif col.images!=images or not math.isclose(col.used,charge,abs_tol=1.e-5):
            note='The checkpoint remains at its earlier charge. The final meter differs.'
        else:
            note='The previous fitted checkpoint remains.'
        print('Run failed. Output unvalidated.',note,repr(exc),file=sys.stderr)
        return 1
    print(f'{a.level} {a.seed}: {col.images} images, {col.used:.3f} full acquisitions, {col.age():.2f} seconds; '+('server meter verified' if col.verified else 'template cost fallback'))
    return 0
if __name__=='__main__':sys.exit(main())
