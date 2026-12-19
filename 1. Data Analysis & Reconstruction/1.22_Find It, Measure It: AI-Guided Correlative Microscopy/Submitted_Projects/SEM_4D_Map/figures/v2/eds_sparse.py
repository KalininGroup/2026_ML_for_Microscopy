"""Brass: can a sparse EDS grid replace the 68-min full map? Subsample the recorded Zn/(Cu+Zn) map every k pixels
(same dwell per pixel), smooth, interpolate back, classify, and compare with the full-map phases."""
import json, glob, numpy as np, tifffile, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from PIL import Image
d = glob.glob('datasets/**/data/Brass/EDS/', recursive=True)[0]
Cu = tifffile.imread(d + 'eds_Cu_element_map.tif').astype(float); Zn = tifffile.imread(d + 'eds_Zn_element_map.tif').astype(float)
R = Zn / (Cu + Zn); Rs = ndi.gaussian_filter(R, 1); ref = Rs > threshold_otsu(Rs); DW = 0.5
out = {'full': dict(pixels=int(R.size), minutes=R.size * DW / 60)}; maps = {1: ref}
for k in [2, 3, 4, 6]:
    cs = ndi.gaussian_filter(R[::k, ::k], 1 / k if k < 3 else 0.7)
    up = ndi.zoom(cs, (R.shape[0] / cs.shape[0], R.shape[1] / cs.shape[1]), order=1); pm = up > threshold_otsu(cs); maps[k] = pm
    n = (R.shape[0] + k - 1) // k * ((R.shape[1] + k - 1) // k)
    out[f'every_{k}'] = dict(pixels=int(n), minutes=round(n * DW / 60, 1), agreement=round(float((pm == ref).mean()), 3))
json.dump(out, open('/home/claude/g122fig/eds_sparse.json', 'w'), indent=1); print(out)
plt.rcParams.update({'font.family': 'Liberation Sans'})
fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
for a, k in zip(ax, [1, 2, 4]):
    a.imshow(maps[k], cmap=matplotlib.colors.ListedColormap(['#C9733A', '#8FA6C9']), interpolation='nearest'); a.axis('off')
plt.tight_layout(w_pad=2); plt.savefig('/home/claude/g122fig/t_eds.png', dpi=110, facecolor='white'); Image.open('/home/claude/g122fig/t_eds.png').convert('RGB').save('/home/claude/g122fig/t_eds.png')
