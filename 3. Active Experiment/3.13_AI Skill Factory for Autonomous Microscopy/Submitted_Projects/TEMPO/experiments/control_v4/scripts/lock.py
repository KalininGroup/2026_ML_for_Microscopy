from pathlib import Path
import hashlib,json
tasks=['eucentric_height','center_c2_aperture','tem_autofocus']
sources=['candidates/height/E2','candidates/aperture/median','candidates/autofocus/adaptive']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=Path('experiments/configurations/regression_lock.json')
assert not lock.exists()
manifest={}
for key,path in zip(tasks,sources):
    for d in ['original',path]:
        p=Path(d,key+'.py')
        manifest[str(p)]=sha(p)
for key in ['find_particles','raster_count']:
    p=Path('integrated_skills',key+'.py')
    manifest[str(p)]=sha(p)
lock.write_text(json.dumps(manifest,indent=2))
