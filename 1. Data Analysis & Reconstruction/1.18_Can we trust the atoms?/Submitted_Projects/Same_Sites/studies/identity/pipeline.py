"""One-way scoring pipeline. Seal all evaluation predictions before reading any evaluation references."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from common import *
from features import matrices
from methods import apply,fit_models,ranks
def prep():
 from outcomes import gather
 lock=locked()
 if out.exists():raise FileExistsError('Use a new IDENTITY_OUT path')
 out.mkdir(parents=True)
 for tag in tags:
    d=matrices('dev',tag);t,stats=gather('dev',tag)
    model=fit_models(d,t)
    put(out/(tag+'-fit.json'),model)
    print('Training',tag,len(d['k']),flush=True)
 put(out/'trained.json',dict(at=stamp(),lock=lock,files={n:H(out/n)for n in ['starter-fit.json','unet-fit.json']}))
def rank():
 lock=locked()
 stamp0=get(out/'trained.json')
 assert stamp0['lock']==lock
 for f,h in stamp0['files'].items():assert H(out/f)==h
 files={}
 for tag in tags:
    model=get(out/(tag+'-fit.json'))
    for ds in sets[1:]:
        data=matrices(ds,tag)
        scores=apply(model,data)
        order={k:ranks(value,data['cut'])for k,value in scores.items()}
        fn=ds+'/'+tag+'-ranks.npz'
        npz(out/fn,cut=data['cut'],k=data['k'],**order)
        files[fn]=H(out/fn)
        print(stamp(),ds,tag,len(data['k']),'linked',flush=True)
 put(out/'predictions.json',dict(at=stamp(),lock=lock,files=files))
def score():
 from outcomes import gather
 lock=locked()
 seal=get(out/'predictions.json')
 assert seal['lock']==lock and len(seal['files'])==10
 for f,h in seal['files'].items():assert H(out/f)==h
 start=stamp()
 assert start>=seal['at']
 files={};counts=[]
 for tag in tags:
    for ds in sets[1:]:
        labels,stats=gather(ds,tag)
        pred=readnp(out/ds/(tag+'-ranks.npz'))
        assert np.array_equal(labels['cut'],pred['cut'])
        fn=ds+'/'+tag+'-scoring.npz';npz(out/fn,**labels)
        files[fn]=H(out/fn)
        for v,r in zip(stats,idx(ds),strict=True):counts.append(dict(ds=ds,tag=tag,id=r['image_id'],group=r['group_id'],**v))
        print(stamp(),ds,tag,'aligned',flush=True)
 writecsv(out/'counts.csv',counts);files['counts.csv']=H(out/'counts.csv')
 put(out/'scored.json',dict(lock=lock,started=start,at=stamp(),files=files,seal=H(out/'predictions.json')))
if __name__=='__main__':{'train':prep,'predict':rank,'score':score}[sys.argv[1]]()
