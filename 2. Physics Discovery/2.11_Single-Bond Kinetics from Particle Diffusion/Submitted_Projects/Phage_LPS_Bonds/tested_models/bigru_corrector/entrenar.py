"""Entrenamiento GPU únicamente con estados sintéticos; real nunca carga targets."""
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from comun import read,write,fingerprint,code_hash,environment,sha
from rasgos import FEATURES,CHANNELS,load_domain
from modelo import Corrector,loss_fn
from metricas import score

def device(technical=False):
    if torch.cuda.is_available():return torch.device('cuda')
    if technical:return torch.device('cpu')
    raise RuntimeError('Activa GPU T4 en Colab. CPU solo se permite en pruebas técnicas diminutas.')

def stores(folders,training=False):
    return {str(Path(p).resolve()):load_domain(p,training) for p in folders}

def references(store):
    return [(mid,t) for mid,d in store.items() for t in d['meta']['tracks']]

def normalizer(store,refs,variant):
    channels=CHANNELS[variant];total=np.zeros(len(channels));square=total.copy();n=0
    for mid,t in refs:
        x=np.asarray(store[mid]['X'][t['start']:t['stop']][:,channels],float)
        total+=x.sum(0);square+=(x*x).sum(0);n+=len(x)
    mean=total/n;std=np.sqrt(np.maximum(square/n-mean*mean,1e-8))
    mean[:2]=0;std[:2]=np.sqrt(np.mean(square[:2]/n))
    std[:2]=np.maximum(std[:2],1e-4)
    for original in [4,11,12]:
        if original in channels:i=channels.index(original);mean[i]=0;std[i]=1
    return dict(mean=mean.tolist(),std=std.tolist(),channels=channels,features=[FEATURES[i] for i in channels],positions=n)

class Windows(Dataset):
    def __init__(self,store,refs,scale,spec,augment=False,targets=False):
        self.store=store;self.scale=scale;self.spec=spec;self.augment=augment;self.targets=targets;self.items=[]
        for mid,t in refs:
            for start in range(t['start'],t['stop'],spec['core']):
                self.items.append((mid,t['start'],t['stop'],start,min(start+spec['core'],t['stop'])))

    def __len__(self):return len(self.items)

    def __getitem__(self,index):
        mid,lo,hi,start,end=self.items[index];halo=self.spec['halo'];length=self.spec['core']+2*halo
        a=max(lo,start-halo);b=min(hi,start+self.spec['core']+halo);offset=a-(start-halo)
        d=self.store[mid];raw=np.array(d['X'][a:b][:,self.scale['channels']],copy=True)
        if self.augment:
            angle=float(torch.rand(())*2*np.pi);c,s=np.cos(angle),np.sin(angle)
            raw[:,:2]=raw[:,:2]@np.array([[c,-s],[s,c]],np.float32)
            if float(torch.rand(()))<.5:raw[:,0]*=-1
        x=np.zeros((length,len(self.scale['channels'])),np.float32)
        x[offset:offset+len(raw)]=(raw-np.array(self.scale['mean']))/np.array(self.scale['std'])
        base=np.full((length,6),-np.log(6),np.float32)
        p=np.asarray(d['P'][a:b],np.float32)
        base[offset:offset+len(p)]=np.log(np.maximum(p,1e-30))
        y=np.full(length,-100,np.int64)
        if self.targets:
            if d['meta']['origin']!='synthetic' or d['y'] is None:raise ValueError('Objetivos reales prohibidos')
            y[halo:halo+end-start]=d['y'][start:end]
        return torch.from_numpy(x.T),torch.from_numpy(base.T),torch.from_numpy(y),index

def build(variant,model_spec):
    return Corrector(len(CHANNELS[variant]),variant,model_spec['hidden'],model_spec['layers'],model_spec['dropout'])

@torch.inference_mode()
def infer(model,store,refs,scale,spec,batch_size,dev):
    ds=Windows(store,refs,scale,spec);loader=DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=0)
    result={mid:np.full((d['meta']['positions'],6),np.nan,np.float32) for mid,d in store.items() if any(m==mid for m,_ in refs)}
    model.eval()
    for x,base,_,indices in loader:
        p=model(x.to(dev),base.to(dev)).softmax(1).transpose(1,2).cpu().numpy()
        for bi,index in enumerate(indices.tolist()):
            mid,_,_,start,end=ds.items[index];result[mid][start:end]=p[bi,spec['halo']:spec['halo']+end-start]
    return result

def evaluate_synthetic(prob,store):
    values=[]
    for mid,p in prob.items():
        if store[mid]['meta']['origin']!='synthetic':raise ValueError('Validación para parada: solo sintética')
        values.append(score(np.asarray(store[mid]['y'])+1,p)['accuracy'])
    return float(np.mean(values))

def atomic_save(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    torch.save(value,tmp);tmp.replace(path)

def checkpoint(path):return torch.load(path,map_location='cpu',weights_only=True)

def fit(train,valid,variant,cfg,out,seed,technical=False,fixed_epochs=None,stop_after=None):
    dev=device(technical);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    trainrefs=references(train);validrefs=references(valid)
    train_keys={(m,t['track_id']) for m,t in trainrefs};valid_keys={(m,t['track_id']) for m,t in validrefs}
    if train_keys&valid_keys:raise ValueError('Trayectoria en entrenamiento y validación')
    for d in list(train.values())+list(valid.values()):
        if d['meta']['origin']!='synthetic':raise ValueError('No se permite entrenar ni parar con bonds reales')
    scale=normalizer(train,trainrefs,variant);spec=cfg['model'];tc=cfg['training'];epochs=int(fixed_epochs or tc['max_epochs'])
    torch.manual_seed(seed)
    if dev.type=='cuda':torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    model=build(variant,spec).to(dev)
    signature=fingerprint(dict(code=code_hash(),cfg=cfg,variant=variant,seed=seed,epochs=epochs,fixed_epochs=fixed_epochs,scale=scale,train={m:read(Path(m)/'meta.json') for m in train},valid={m:read(Path(m)/'meta.json') for m in valid},environment=environment()))
    if (out/'result.json').exists():
        done=read(out/'result.json')
        if done['signature']!=signature:raise ValueError('RUN_ID incompatible con código/config/datos/entorno')
        if not (out/'best.pt').exists():raise FileNotFoundError(out/'best.pt')
        return done
    optimizer=torch.optim.AdamW(model.parameters(),lr=tc['lr'],weight_decay=tc['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs,eta_min=tc['lr']*.05)
    def frozen(epoch):return dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},scale=scale,spec=spec,variant=variant,epoch=epoch,seed=seed,signature=signature)
    best=-1.;best_epoch=0;bad=0;history=[];start=0;best_model=frozen(0)
    if validrefs:
        initial=infer(model,valid,validrefs,scale,spec,tc['batch_size'],dev)
        best=evaluate_synthetic(initial,valid);atomic_save(best_model,out/'best.pt')
    latest=out/'last.pt'
    if latest.exists():
        try:saved=checkpoint(latest)
        except (RuntimeError,EOFError,OSError):saved=checkpoint(out/'last.previous.pt')
        if saved['signature']!=signature:raise ValueError('Checkpoint incompatible; otro RUN_ID requerido')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        start=saved['epoch'];best=saved['best'];best_epoch=saved['best_epoch'];bad=saved['bad'];history=saved['history'];best_model=saved['best_model']
        atomic_save(best_model,out/'best.pt')
    ds=Windows(train,trainrefs,scale,spec,True,True)
    for epoch in range(start,epochs):
        if validrefs and bad>=tc['patience']:break
        begun=time.monotonic();torch.manual_seed(seed+epoch)
        if dev.type=='cuda':torch.cuda.manual_seed_all(seed+epoch)
        loader=DataLoader(ds,batch_size=tc['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(seed+epoch),num_workers=0)
        total=count=0;model.train()
        for x,base,y,_ in loader:
            x=x.to(dev);base=base.to(dev);y=y.to(dev);optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(x,base),y,base,variant,tc['kl_to_v5'])
            if not torch.isfinite(loss):raise FloatingPointError('Pérdida no finita')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            n=int(y.ne(-100).sum());total+=float(loss.detach())*n;count+=n
        scheduler.step()
        accuracy=evaluate_synthetic(infer(model,valid,validrefs,scale,spec,tc['batch_size'],dev),valid) if validrefs else float(epoch+1)
        if accuracy>best+tc['min_delta']:
            best=accuracy;best_epoch=epoch+1;bad=0;best_model=frozen(epoch+1);atomic_save(best_model,out/'best.pt')
        else:bad+=1
        entry=dict(epoch=epoch+1,loss=total/count,validation_synthetic_accuracy=accuracy if validrefs else None,lr=optimizer.param_groups[0]['lr'],seconds=time.monotonic()-begun);history.append(entry)
        if latest.exists():shutil.copy2(latest,out/'last.previous.pt')
        atomic_save(dict(signature=signature,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch+1,best=best,best_epoch=best_epoch,bad=bad,history=history,best_model=best_model),latest)
        write(out/'history.json',history)
        print(f'{variant} seed={seed} epoch={epoch+1}/{epochs} loss={entry["loss"]:.4f} val_synthetic={accuracy:.4f}',flush=True)
        if stop_after and epoch+1>=stop_after:return dict(interrupted=True)
    result=dict(signature=signature,variant=variant,best_epoch=best_epoch,epochs_completed=len(history),best_synthetic_accuracy=best if validrefs else None,target_origin='synthetic',device=str(dev),parameters=sum(p.numel() for p in model.parameters()),environment=environment())
    write(out/'result.json',result);return result

def predict(path,store,technical=False,batch_size=32):
    dev=device(technical);c=checkpoint(path);model=build(c['variant'],c['spec']).to(dev);model.load_state_dict(c['model'])
    return infer(model,store,references(store),c['scale'],c['spec'],batch_size,dev)
