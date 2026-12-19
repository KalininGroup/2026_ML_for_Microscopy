import json, glob, os, numpy as np
import tifffile as tf
B="1p22/data/Brass/FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass/"
def info(p):
    a=tf.imread(B+p+".tif").astype(float) if os.path.exists(B+p+".tif") else np.load(B+p+".npy")
    j=json.load(open(B+p+".json")) if os.path.exists(B+p+".json") else {}
    return a,j
for p in ["SEM_BSD_AFM/sem_secondary_electron","SEM_BSD_AFM/bsd_NE","SEM_BSD_AFM/composition_processed","SEM_BSD_AFM/height_shape_from_shading_processed","SEM_BSD_AFM/afm_height_trace_processed","SEM_BSD_AFM/afm_height_trace_processed_feature_aligned_to_sem","EDS/eds_Cu_map_on_sem_grid","EDS/eds_Cu_element_map"]:
    a,j=info(p); print(p,a.shape,"nan",int(np.isnan(a).sum()),"min/max/mean %.4g %.4g %.4g"%(np.nanmin(a),np.nanmax(a),np.nanmean(a)))
    keys=[k for k in j if k.lower() in ("units","xstart","xend","ystart","yend","xsize","ysize","unit","scansize","pixelsize","name","description","method")]
    print("   ",{k:j[k] for k in keys}, list(j)[:25])
