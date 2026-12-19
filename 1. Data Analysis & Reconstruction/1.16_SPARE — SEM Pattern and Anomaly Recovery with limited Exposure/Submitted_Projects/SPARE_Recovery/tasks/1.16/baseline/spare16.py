import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(16)
y,x=np.indices((256,256))
film=0.5+0.32*np.cos(2*np.pi*x/16)
truth=np.zeros_like(x,bool)
for i,j in [(45,64),(100,120),(193,192),(150,40)]:
    truth|=(x-i)**2+(y-j)**2<=7**2
clean=np.where(truth,1-film,film)
frames=clean+rng.normal(0,.22,(4,*x.shape))
den=gaussian_filter(frames.mean(0),.9)
template=np.tile(np.median(den.reshape(-1,16),axis=0),(256,16))
mask=gaussian_filter(abs(den-template),2)>.17
def psnr(a): return -10*np.log10(np.mean((a-clean)**2))
print('synthetic frames',len(frames),'PSNR dB single %.4f denoised %.4f'%(psnr(frames[0]),psnr(den)))
print('defect Dice %.4f IoU %.4f'%(2*(mask&truth).sum()/(mask.sum()+truth.sum()),(mask&truth).sum()/(mask|truth).sum()))
