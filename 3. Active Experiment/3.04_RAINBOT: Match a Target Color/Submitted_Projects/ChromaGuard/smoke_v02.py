import time, json
import numpy as np
import cv2
from filter_v02 import correct
rng=np.random.default_rng(17); h,w=720,1280
plastic=np.array([226,222,216]); image=np.broadcast_to(plastic,(h,w,3)).copy().astype(np.uint8)
wells={f'{row}{c+1}':[290+c*140,150+i*140] for i,row in enumerate('ABCD') for c in range(6)}
radius={k:28 for k in wells}; info={'wells':wells,'radius':radius,'plastic':plastic.tolist()}
for x,y in wells.values(): cv2.circle(image,(x,y),43,tuple(map(int,rng.integers(40,190,3))),-1)
x=np.arange(w)/w-.5;y=np.arange(h)/h-.5
gain=(1+.22*x[None,:]-.16*y[:,None])[...,None]*np.array([.91,.98,.86]); distorted=np.clip(np.rint(image*gain),0,255).astype(np.uint8)
t=time.perf_counter(); output,flags=correct(distorted,info); elapsed=time.perf_counter()-t
coords=np.array(list(wells.values())); original=image[coords[:,1],coords[:,0]].astype(float)
raw=distorted[coords[:,1],coords[:,0]].astype(float); fixed=output[coords[:,1],coords[:,0]].astype(float)
mae=lambda a:float(np.mean(np.abs(a-original)))
assert output.shape==image.shape and output.dtype==np.uint8 and set(flags)<=set(wells)
assert elapsed<10 and mae(fixed)<mae(raw)
# Added occlusion test, not an official anomaly benchmark.
spoiled=distorted.copy(); cv2.rectangle(spoiled,(wells['B3'][0]-25,wells['B3'][1]-12),(wells['B3'][0]+8,wells['B3'][1]+12),(245,245,245),-1)
_, bad=correct(spoiled,info)
assert 'B3' in bad, bad
print(json.dumps({'test':'synthetic only','raw_well_center_rgb_mae':mae(raw),'corrected_well_center_rgb_mae':mae(fixed),'runtime_s':elapsed,'clean_flags':flags,'occlusion_flags':bad,'status':'PASS'},indent=2))
