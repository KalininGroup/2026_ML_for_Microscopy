"""Family-level estimates on the strictly withheld central angles."""
from path_effect_stats import score,np,BITS,json,Path,argparse,hashlib
def measure(root,verify):
    d=json.loads((root/'design.json').read_text())
    assert d['seed']==912811 and d['arms']==['U0','DA']
    assert d['lock']==hashlib.sha256((root/'locked.json').read_bytes()).hexdigest()
    assert d['plan']==hashlib.sha256(Path(__file__).with_name('MIXPATH.md').read_bytes()).hexdigest()
    assert d['banks']==['reference','adapted']
    assert not set(d['train_vertices'])&set(d['test_vertices'])
    assert sorted(set(np.vstack(list(d['test'].values())).ravel()))==d['test_vertices']
    assert sorted(set(np.vstack(list(d['train'].values())).ravel()))==d['train_vertices']
    with np.load(root/'scores.npz',allow_pickle=False)as t:
        y=t['score'];m=t['material'];extra=t['extra'];src=t['origin']
        r=t['render'];h=t['drift'];rep=t['rep']
    n=len(src)
    assert y.shape==(n,2,2,8) and np.isfinite(y).all()
    assert n==6*8*len(d['source']) and np.array_equal(np.unique(src),d['source'])
    assert np.unique(((src*6+rep)*4+h)*2+r).size==n
    coords=np.array(d['labels'])
    assert set(coords[d['train_vertices'],0])=={100,102,108,110}
    assert set(coords[d['test_vertices'],0])=={104,106}
    assert all(list(v) in d['test'][str(i)] for i,v in zip(src,m))
    assert np.array_equal(coords[src],coords[m[:,0]])
    assert np.all(abs(coords[m]-coords[src][:,None,:])==BITS*[2,20,10])
    assert np.all(np.diff(src.reshape(-1,8),axis=1)==0)
    assert np.all(np.diff(rep.reshape(-1,8),axis=1)==0)
    assert np.all(r.reshape(-1,8)==np.repeat([0,1],4))
    assert np.all(h.reshape(-1,8)==np.tile(np.arange(4),2))
    clean=np.repeat((extra.reshape(-1,2,4,2,8).max((1,3,4))==0)[:,None,:],2,axis=1).ravel()
    family=coords[src,1]*100+coords[src,2]
    answer=dict(seed=912812,draws=20000,sources=len(d['source']),eligible=len(d['test_vertices']),n=n*8*2,
                metric_order=['fpr','tpr','auc'])
    for section,mask in [('all',np.ones(n,bool)),('supported',clean)]:
        geo=answer[section]={}
        for q,view in enumerate(['native','uniform']):
            use=mask&(r==q)
            g=family[use];keys=np.unique(g)
            chosen=np.random.default_rng(912812).integers(len(keys),size=(20000,len(keys)))
            comp=geo[view]=dict(families=keys.tolist(),pairs=int(use.sum()*8))
            for i,arm in enumerate(d['arms']):
                tab=comp[arm]={k:score(y[use,i,j],g,keys,0.)for j,k in enumerate(d['banks'])}
                delta=np.array(tab['adapted']['by_family'])-np.array(tab['reference']['by_family'])
                lo,hi=np.percentile(delta[chosen].mean(1),[2.5,97.5],axis=0)
                tab['gain']=dict(estimate=delta.mean(0).tolist(),low=lo.tolist(),high=hi.tolist())
                for k in d['banks']:
                    f,t,_=tab[k]['mean']
                    tab[k]['control']=f<=.05 and t>=.5 and tab[k]['backgrounds']['stable'][0]<=.05
                if section=='all':print(view,arm,[tab[k]['mean']for k in d['banks']],tab['gain'])
    b=answer['all']['native']
    base=b['DA']['gain']
    answer['success']=base['estimate'][2]>=.05 and base['low'][2]>0 and b['U0']['gain']['estimate'][2]>=-.03
    file=root/'summary.json'
    if verify: assert json.loads(file.read_text())==answer
    else:file.write_text(json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    measure(a.folder,a.verify)
