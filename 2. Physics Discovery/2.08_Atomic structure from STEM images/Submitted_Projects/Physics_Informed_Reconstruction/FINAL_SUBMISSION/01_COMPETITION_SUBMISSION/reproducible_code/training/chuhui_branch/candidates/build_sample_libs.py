"""Mold libraries that hide each training SAMPLE (not its whole formula), to mirror the real test:
55% of test images share a formula with training (other structures of the same compound).
Same construction as repo/runtime/00_baseline/build.py (its out-of-fold branch), but the filter is
  group(sample) = sha256(str(sample_id)) % 3   instead of   sha256(formula) % 3.
Also checks that the rebuilt formula-fold library f0 matches the shipped models/f0.pkl.
Writes bench/out/libs/s{0,1,2}.pkl"""
import os,sys,hashlib,pickle
B='/home/chenchuhuihu/hackthon/repo/runtime/00_baseline';os.chdir(B);sys.path.insert(0,B)
import build as BLD
from build import lib,formula,fold
from collections import defaultdict,Counter
def sgroup(sid):return int(hashlib.sha256(str(sid).encode()).hexdigest(),16)%3
OUT='/home/chenchuhuihu/hackthon/bench/out/libs';os.makedirs(OUT,exist_ok=True)
def make(keep,path):
 """run build.build's body for the given kept entries (out-of-fold branch), writing to path"""
 orig=BLD.lib
 try:
  BLD.lib={k:a for k,a in orig.items() if keep(a)}
  cwd=os.getcwd();os.chdir(OUT);os.makedirs('models',exist_ok=True)
  BLD.build(0)   # f<3 branch; its own filter is fold(formula)!=0, so neutralise it:
 finally:BLD.lib=orig;os.chdir(cwd)
if __name__=='__main__':
 # neutralise the formula filter inside build(): patch fold so nothing is filtered out by it
 real_fold=BLD.fold;BLD.fold=lambda q:-1
 # 1) sanity: rebuild formula fold 0 and compare with the shipped library
 make(lambda a:real_fold(formula(a))!=0,None);os.replace(OUT+'/models/f0.pkl',OUT+'/check_f0.pkl')
 a=pickle.load(open(OUT+'/check_f0.pkl','rb'));b=pickle.load(open(B+'/models/f0.pkl','rb'))
 print('rebuilt f0 vs shipped f0: templates',len(a['templates']),len(b['templates']),' ids equal',sorted(a['ids'])==sorted(b['ids']))
 # 2) sample-hidden libraries
 for g in range(3):
  make(lambda a,g=g:sgroup(a['sid'])!=g,None);os.replace(OUT+'/models/f0.pkl',OUT+f'/s{g}.pkl')
  print('sample group',g,'library built',flush=True)
 # how many training images keep a same-formula sibling in their library
 byf=defaultdict(list)
 for a in lib.values():byf[formula(a)].append(sgroup(a['sid']))
 n=sum(any(o!=sgroup(a['sid']) for o in byf[formula(a)] if True) and len(byf[formula(a)])>1 and sum(o!=sgroup(a['sid']) for o in byf[formula(a)])>0 for a in lib.values())
 print('training images whose formula has a sibling in their library:',n,'of',len(lib))
