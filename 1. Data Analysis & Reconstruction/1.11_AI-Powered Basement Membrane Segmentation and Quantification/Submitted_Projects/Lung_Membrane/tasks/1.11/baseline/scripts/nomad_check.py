"""Load one NOMAD TEM .nxs (image + basal-lamina mask) and the matching TIF. Usage: python -I nomad_check.py <nxs> <tif>"""
import sys, time, h5py, numpy as np, tifffile
t=time.time()
with h5py.File(sys.argv[1],"r") as h:
    img=h["entry1/measurement/event1/image1/image_2d/real"][()]
    has_mask="event2" in h["entry1/measurement"]
    mask=h["entry1/measurement/event2/image1/image_2d/real"][()] if has_mask else None
print("nxs image",img.shape,img.dtype,"has_mask",has_mask)
if has_mask: print("mask",mask.shape,mask.dtype,"unique",np.unique(mask)[:5],"marked_px",int((mask>0).sum()),"frac_pct",round(100*(mask>0).mean(),2))
tif=tifffile.imread(sys.argv[2]); print("tif",tif.shape,tif.dtype)
print("wall_s",round(time.time()-t,2))
