"""Krypton · usa únicamente el checkpoint E4 propio. No entrena ni toca el repositorio."""
from pathlib import Path
import os,json,zipfile,tempfile,hashlib,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from PIL import Image
try:
    import h5py
except ImportError:
    sys.exit('Falta h5py. En MICHack_env ejecuta python -m pip install h5py')
from dynamic_network_architectures.architectures.unet import PlainConvUNet
import torch
from torch import nn
class TEMNet(nn.Module):
    """PlainConvUNet 2D E4, solo salida a máxima resolución."""
    def __init__(self,widths):
        super().__init__()
        def block(a,b,s):
            return nn.Sequential(nn.Conv2d(a,b,3,s,1),nn.InstanceNorm2d(b,affine=True),nn.LeakyReLU(.01),
                                 nn.Conv2d(b,b,3,1,1),nn.InstanceNorm2d(b,affine=True),nn.LeakyReLU(.01))
        self.enc=nn.ModuleList(block(widths[i-1] if i else 1,b,2 if i else 1) for i,b in enumerate(widths))
        self.up=nn.ModuleList(nn.ConvTranspose2d(widths[i],widths[i-1],2,2) for i in reversed(range(1,len(widths))))
        self.dec=nn.ModuleList(block(2*b,b,1) for b in reversed(widths[:-1]))
        self.head=nn.Conv2d(widths[0],2,1)
    def forward(self,x):
        skips=[]
        for layer in self.enc:
            x=layer(x)
            skips.append(x)
        for up,dec,skip in zip(self.up,self.dec,skips[-2::-1]):
            x=dec(torch.cat([up(x),skip],dim=1))
        return self.head(x)

def export(project):
    torch.set_num_threads(2)
    root=project/'experiments/TEM_E4'
    ds='Dataset614_TEM_E4'
    source=root/'nnUNet_results'/ds/'nnUNetTrainer_20epochs__nnUNetPlans__2d/fold_0/checkpoint_final.pth'
    if not source.is_file():raise FileNotFoundError(source)
    raw=project/'data/raw'
    files=[p for p in raw.rglob('*.nxs') if 'hackathon0031' in p.name.lower() and not p.name.startswith('._')]
    candidates=[]
    for p in files:
        with h5py.File(p,'r') as h:
            path='entry1/measurement/event2/image1/image_2d/real'
            if path not in h:continue
            y=h[path][()]
            if not np.any(y):continue
            with h5py.File(raw/'SEM_nxs_files/03_Image_sequence_sorted_Hackathon0031.nxs') as original:
                x=original[path.replace('event2','event1')][()]
            if x.dtype!=np.uint8 or x.ndim!=2 or x.shape!=y.shape or not np.isin(y,[0,1,255]).all():
                raise ValueError(f'Formato no esperado {p.name}')
            candidates.append((x,(y>0).astype(np.uint8)))
    if len(candidates)!=1:raise ValueError(f'Se esperaba un único corte 0031 con máscara. Encontrados {len(candidates)} en {raw}')
    x,y=candidates[0]
    print('SEM 0031',x.shape,'positivos',int(y.sum()),f'{100*y.mean():.5f}%')
    cfg=json.loads((root/'nnUNet_preprocessed'/ds/'nnUNetPlans.json').read_text())['configurations']['2d']
    n=len(cfg['conv_kernel_sizes'])
    widths=[min(cfg['UNet_base_num_features']*2**i,cfg['unet_max_num_features']) for i in range(n)]
    if n!=8 or cfg['patch_size']!=[512,512] or cfg['normalization_schemes']!=['ZScoreNormalization']:
        raise ValueError('Los planes difieren de E4')
    ref=PlainConvUNet(1,n,widths,nn.Conv2d,cfg['conv_kernel_sizes'],cfg['pool_op_kernel_sizes'],cfg['n_conv_per_stage_encoder'],2,
        cfg['n_conv_per_stage_decoder'],conv_bias=True,norm_op=nn.InstanceNorm2d,norm_op_kwargs={'eps':1e-5,'affine':True},
        nonlin=nn.LeakyReLU,nonlin_kwargs={'inplace':True},deep_supervision=True)
    # Exclusivamente tu propio archivo local de entrenamiento, nunca checkpoints ajenos.
    weights=torch.load(source,map_location='cpu',weights_only=False)['network_weights']
    ref.load_state_dict({k.removeprefix('module.').removeprefix('_orig_mod.'):v for k,v in weights.items()},strict=True)
    del weights
    model=TEMNet(widths)
    def copy(dst,src):
        layers=[m for m in src.modules() if type(m) in (nn.Conv2d,nn.InstanceNorm2d)]
        if len(layers)!=4:raise ValueError('Bloque incompatible')
        for idx,m in zip([0,1,3,4],layers):dst[idx].load_state_dict(m.state_dict())
    for d,s in zip(model.enc,ref.encoder.stages):copy(d,s)
    for d,s in zip(model.dec,ref.decoder.stages):copy(d,s)
    model.up.load_state_dict(ref.decoder.transpconvs.state_dict())
    model.head.load_state_dict(ref.decoder.seg_layers[-1].state_dict())
    ref.eval();model.eval()
    with torch.inference_mode():
        sample=torch.from_numpy(x[:512,:512].copy()).float()[None,None]
        sample=(sample-sample.mean())/sample.std().clamp_min(1e-6)
        a=ref(sample)[0];b=model(sample)
        torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
        err=float((a-b).abs().max())
    meta=dict(source='TEM E4 Fold 0 final',widths=widths,shape=list(x.shape),positive=int(y.sum()),nm_per_px=7.0,max_logit_difference=err)
    out=project/'E4_0031.zip'
    if out.exists():raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=project) as tmp:
        tmp=Path(tmp)
        torch.save(model.state_dict(),tmp/'tem.pt')
        Image.fromarray(x).save(tmp/'0031.png')
        Image.fromarray(y*255).save(tmp/'mask.png')
        (tmp/'config.json').write_text(json.dumps(meta))
        with zipfile.ZipFile(tmp/'s3.zip','w') as z:
            for name in ['config.json','tem.pt','0031.png','mask.png']:z.write(tmp/name,name)
        with zipfile.ZipFile(tmp/'s3.zip') as z:
            if z.testzip():raise IOError('ZIP dañado')
        (tmp/'s3.zip').replace(out)
    print('Verificación de logits',err,'·',out,round(out.stat().st_size/1e6,1),'MB')
if __name__=='__main__':export(Path.home()/'Documentos/MICHackChall111')
