"""Dry run on artificial lattices. No experiment images or detector outputs are opened."""
from pathlib import Path
import tempfile,sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import base
from base import *
import predict,score,summarize_pair as st,check
import sources
def main():
 with tempfile.TemporaryDirectory(dir=root.parent)as tmp:
  mock=Path(tmp)
  file=mock/'Lock.json'
  put(file,{'files':{}})
  demo=sha(file)
  for m in [predict,score,st,check]:
   m.out=mock
   m.root=mock
   m.lock=lambda:demo
  def fields(ds,tag):
   for j in range(5):
    raw=np.array([[5.,9.,.8],[17.,10.,.98],[50.,12.,.9],[62.,12.,.8],[102.,20.,.75],[112.,20.,.96]])
    filt=raw[:-1].copy()
    filt[:,0]+=np.array([.5,-.5,-.45,.52,.45])
    if j%2==1:filt=raw.copy()
    yield ds+'-'+str(j),'grp'+str(j%4),raw,filt
  def labels(ds,tag):
   for name,g,a,b in fields(ds,tag):
    y=a[:,:2]
    ids=score.match_again(a,b,y,2)
    yield y,ids,dict(image_id=name,raw_edges=3,lost=int(len(a)>len(b)))
  score.old_labels=labels
  score.records=lambda ds:[{'nm':.007+i*.004,'noise':str(i)}for i in range(5)]
  score.fields=fields
  predict.fields=fields
  predict.predict(False)
  score.score(False)
  st.evaluate(False)
  check.check_files()
  for d,t in get(mock/'metrics.json').items():
   assert t['unet']['P']['hits']['contract']==3
   assert t['unet']['Q']['hits']['weighted']==3
  print('All mock checks passed')
if __name__=='__main__':main()
