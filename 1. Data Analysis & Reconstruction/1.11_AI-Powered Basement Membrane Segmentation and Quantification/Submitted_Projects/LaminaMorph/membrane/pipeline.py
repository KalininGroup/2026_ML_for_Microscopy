from pathlib import Path
import re,torch,cv2,json
from .inputs import read,cases
from .inference import load_model,segment
from .report import save,process,finish

def analyze(paths,modality,nm_px=None,output='results/run',models='models',device='cpu'):
    """One modality per batch. A CSV can override pixel size per input."""
    method={'TEM':'S1','SEM':'S3'}[modality]
    jobs=list(cases(paths,nm_px))
    if not jobs or any(not s or not 0<s<float('inf') or not p.is_file() for p,s in jobs):
        raise ValueError('Check files and positive nm/px calibration')
    if device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    cv2.setNumThreads(2)
    net=load_model(models,method,device)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    rows=[];links=[];sources={}
    for i,(path,s) in enumerate(jobs,1):
        case=f'{i:03}_'+re.sub('[^A-Za-z0-9_-]','_',path.stem)[:60]
        a=read(path);mask=segment(net,a)
        flag=mask.mean()<.0001 or mask.mean()>.5
        status='QC failed' if flag else ('SEM experimental · verify' if modality=='SEM' else 'TEM fold 0 · verify')
        save(out,case,a)
        process(out,rows,links,case,method,s,a,mask,status)
        sources[case]=dict(file=path.name,modality=modality,nm_px=s,model=method,device=device)
        (out/'sources.json').write_text(json.dumps(sources,indent=2))
        finish(out,rows,links)
    return rows
