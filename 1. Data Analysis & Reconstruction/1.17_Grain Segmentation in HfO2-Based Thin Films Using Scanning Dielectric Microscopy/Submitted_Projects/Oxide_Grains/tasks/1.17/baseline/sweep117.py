import sys,glob,numpy as np
sys.path.insert(0,'/Users/fabijanpitlovic/Documents/mic-hackathon-3/data-access-a')
from park import load_park
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
def n(img,sigma):
    s=ndi.gaussian_filter(img,sigma); return len(peak_local_max(s,min_distance=3,exclude_border=False))
d='d117/repo/2026_SKKU_Hackathon/Hackathon/HZO/Position 1/SDM'
rng=np.random.default_rng(0)
print('HZO P1: marker (=grain) count vs gaussian sigma [px]; surrogate = same image with Fourier phases randomized')
print('sigma topo topo_surrogate sdm_amp sdm_amp_surrogate')
im={}
for k,pat in (('topo','*Z Height*'),('amp','*Aux4*')):
    a,h=load_park(glob.glob(d+'/'+pat)[0]); a=a-ndi.gaussian_filter(a,20); im[k]=a
    F=np.fft.fft2(a); ph=np.exp(1j*np.angle(np.fft.fft2(rng.standard_normal(a.shape)))); im[k+'_s']=np.real(np.fft.ifft2(np.abs(F)*ph))
for s in (1.0,1.5,2.0,3.0,4.0):
    print(s,n(im['topo'],s),n(im['topo_s'],s),n(im['amp'],s),n(im['amp_s'],s))
