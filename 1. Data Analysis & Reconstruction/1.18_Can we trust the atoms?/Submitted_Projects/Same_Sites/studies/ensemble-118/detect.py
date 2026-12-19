"""Run the ensemble detector on one image. The image is a 2-D array in a .npy file, or any image file Pillow can open.
Usage: python -E -B detect.py image.npy [out.csv] [--wide]      (PyTorch; uses the GPU if there is one, else the CPU)
--wide loads the weights of ../wide-118, trained over a wider range of column spacings, in place of the first ones.
Writes x, y in pixels, the mean peak height and the lowest height among the five members, one detection per row."""
import sys
from pathlib import Path
import numpy as np
import torch
import ens118 as E
def detect(img,cut=None,vote=None,device=None,weights=None):
    """detections (x, y), mean height and weakest-member height for one image, with the registered cutoff and vote unless given"""
    cut=E.DET[0] if cut is None else cut;vote=E.DET[1] if vote is None else vote;device=device or('cuda' if torch.cuda.is_available() else 'cpu')
    ms=[]
    for s in torch.load(weights or E.HERE/'weights-synthetic.pt',map_location='cpu',weights_only=True):
        m=E.net(torch);m.load_state_dict(s);ms.append(m.eval().to(device))
    x=E.scale(np.asarray(img,float));h,w=x.shape;x=np.pad(x,((0,(-h)%4),(0,(-w)%4)),mode='reflect')
    with torch.no_grad():
        t=torch.from_numpy(x)[None,None].to(device);maps=np.stack([E.norm(m(t)[0,0,:h,:w].float().cpu().numpy().astype(np.float64)) for m in ms])
    mean=maps.mean(0);xy=np.asarray(E.T.starter_fast.predict(mean,0.,4,cut)['xy'],float).reshape(-1,2)
    low=np.array([min(E.peak(D,p)[1] for D in maps) for p in xy]) if len(xy) else np.empty(0);hm=np.array([E.peak(mean,p)[1] for p in xy]) if len(xy) else np.empty(0)
    k=low>=vote;return xy[k],hm[k],low[k]
if __name__=='__main__':
    wide='--wide' in sys.argv;sys.argv=[a for a in sys.argv if a!='--wide'];p=Path(sys.argv[1])
    if p.suffix=='.npy':img=np.load(p)
    else:
        from PIL import Image
        img=np.asarray(Image.open(p).convert('F'))
    xy,hm,low=detect(img,weights=E.ROOT/'wide-118'/'weights-wide.pt' if wide else None);out=Path(sys.argv[2]) if len(sys.argv)>2 else p.with_suffix('.columns.csv')
    np.savetxt(out,np.column_stack([xy,hm,low]),delimiter=',',header='x_px,y_px,mean_height,weakest_member_height',comments='',fmt='%.4f');print(len(xy),'columns written to',out)
