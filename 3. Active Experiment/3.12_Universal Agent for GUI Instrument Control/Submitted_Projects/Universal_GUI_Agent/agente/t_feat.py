"""Practica: que se ve y que cuenta el corrector en find_feature del TEM segun el aumento y la posicion."""
import sys, json, cv2, numpy as np
from mlm3 import gui_agent as ga
gui=sys.argv[1]
b=ga.Bench(gui, ga.PLACEMENTS[0], True, "jeol", 1, 1); c=ga.Checker(b); ga.prepare(c); b.screen.wait(2)
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
m=c.m; print(m.specimen.stage.position)
mags=[v.nominal for v in m.optics.magnification.available_values]; print([round(x) for x in mags])
def truth():
    t=json.loads(m.service.autoscript.server.configuration.get_value("twin.mtruth")); o=(t.get("last") or {}).get("objects"); return str(o)[:260]
for dx,dy in ((0,0),(2e-6,1e-6),(5e-6,5e-6)):
    m.specimen.stage.relative_move(StagePosition(x=dx,y=dy))
    for mg in (36000,92000,200000):
        mm=min(mags,key=lambda v:abs(v-mg)); m.optics.magnification.value=next(v for v in m.optics.magnification.available_values if v.nominal==mm)
        print(dx,dy,mm,c.feature_in_view(),truth(),flush=True)
        im=m.acquisition.acquire_camera_image(CameraType.BM_CETA,512,0.5).data.astype(float)
        lo,hi=np.percentile(im,(1,99)); cv2.imwrite("caps/feat_%g_%d.png"%(dx*1e6,mg/1000),np.clip((im-lo)/(hi-lo)*255,0,255).astype(np.uint8))
b.close()
