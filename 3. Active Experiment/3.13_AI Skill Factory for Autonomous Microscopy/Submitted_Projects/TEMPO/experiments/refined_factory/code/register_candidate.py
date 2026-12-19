"""Combine reference-image registration with a large-particle repair from the twin."""
from twin_repair import ROOT,modify
import json,shutil
from pathlib import Path
def build():
    out=ROOT/'registered'
    shutil.copytree(ROOT/'merged',out,dirs_exist_ok=True)
    path=out/'find_particles.py'
    base=path.read_text()
    reply=json.loads((ROOT/'repair/1/find_particles.json').read_text())
    settings=json.loads(reply['answer'])
    tuned=modify(base,'find_particles',settings)
    # Preserve the original calibration for smaller size classes.
    s=base.replace('def run(',Path('alignment.txt').read_text()+'\ndef run(')
    s=s.replace('        mag.value=min','''        m.optics.intensity=.65
        ref=m.acquisition.acquire_camera_image(CameraType.BM_CETA,2048,4.)
        mag.value=min''')
    s=s.replace('        found=[]',f'''        ox,oy=align(ref,im)
        large=size_nm[0]>=40 and aspect[0]<3
        threshold={settings[2]} if large else 5.
        found=[]''')
    s=s.replace('cd = d * 0.86',f'cd = d * ({settings[0]} if min_size>=40 else 0.86)')
    s=s.replace('pixel_size.x*1e9):','pixel_size.x*1e9,threshold):')
    s=s.replace('            if choose','            if max(abs(x+ox),abs(y+oy))>3000: continue\n            if choose')
    s=s.replace('1e9+x)','1e9+x+ox)').replace('1e9+y)','1e9+y+oy)')
    compile(s,str(path),'exec')
    path.write_text(s)
if __name__=='__main__':build()
