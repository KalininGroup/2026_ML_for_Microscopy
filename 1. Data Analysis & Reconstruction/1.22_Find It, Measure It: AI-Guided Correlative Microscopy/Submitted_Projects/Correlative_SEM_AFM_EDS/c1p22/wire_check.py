import sys; sys.path.insert(0,"c1p22")
from common import *
D="Superconducting_Wire/**/AFM_SEM_EDS/"
a60=load(D+"afm_topography_retrace_60um_500px.tif")[0]; a20=load(D+"afm_topography_retrace_20um_500px.tif")[0]
m=np.ones(a60.shape,bool)
print("direct NCC a60 vs a20 (same pixels):", round(ncc(a60,a20,m),4), " max|a60-a20| %.4g, std a60 %.4g std a20 %.4g"%(np.abs(a60-a20).max(),a60.std(),a20.std()))
print("identical arrays:", np.array_equal(a60,a20), " metadata min/max a60", a60.min(), a60.max(), "a20", a20.min(), a20.max())
for nm in ("afm_topography_retrace_60um_500px","afm_topography_retrace_20um_500px"):
    j=load(D+nm+".tif")[1]; print(nm, j["source_hdf5_dataset"], j["scan_width_um"], j["region_name"])
