"""Step 1 candidate D: local VLM. Usage: step1_vlm.py <model> <mode: img|imgcap> <gold|all> <out.json>"""
import csv, json, sys, base64, io, re, urllib.request, concurrent.futures as cf
from PIL import Image
ROOT='/work'; model,mode,scope,outp=sys.argv[1:5]; URL=sys.argv[5] if len(sys.argv)>5 else 'http://localhost:8431/v1/chat/completions'
items={r['item_id']:r for r in csv.DictReader(open(ROOT+'/pilot/data/items.csv')) if r['kind']=='fig'}
cheap=json.load(open(ROOT+'/pilot/data/step1_cheap.json'))
ids=json.load(open(ROOT+'/pilot/eval/gold_sample_ids.json')) if scope=='gold' else list(items)
PROMPT='''You are sorting figures from materials-science papers. Look at the figure and choose ONE type:
- sem: only scanning electron microscope (SEM) micrographs (grayscale surface/cross-section images, often with a scale bar or instrument data bar). Arrows, text labels and small insets are fine.
- sem_mixed: SEM micrographs together with something else in the same figure (charts, EDS spectra or element maps, histograms, photographs, other microscopy).
- other_microscopy: microscope or tomography images that are NOT SEM (TEM/STEM, optical, fluorescence, AFM, X-ray CT, EPMA maps), with or without charts.
- graph: charts, plots, spectra, diffraction patterns, phase diagrams, EDS spectra only.
- schematic: diagrams, flowcharts, process illustrations, drawings.
- photo: ordinary camera photographs of specimens or equipment.
%s
Answer with JSON only: {"type": "<one of the six>", "n_sem_panels": <number of separate SEM image panels, 0 if none>}'''
def b64(path):
    im=Image.open(path).convert('RGB'); im.thumbnail((1280,1280)); b=io.BytesIO(); im.save(b,'JPEG',quality=88); return base64.b64encode(b.getvalue()).decode()
def ask(i):
    r=items[i]; cap=cheap[i]['cap']
    extra=('Caption: '+cap[:600]) if mode=='imgcap' else ''
    body={'model':model,'temperature':0,'max_tokens':60,'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+b64(f"{ROOT}/figure/{r['paper']}/{r['file']}")}},{'type':'text','text':PROMPT%extra}]}]}
    for _ in range(3):
        try:
            t=json.load(urllib.request.urlopen(urllib.request.Request(URL,json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=300))['choices'][0]['message']['content']
            m=re.search(r'\{.*\}',t,re.S); j=json.loads(m.group(0)); return i,j
        except Exception as e: err=str(e)
    return i,{'type':'ERROR','err':err[:100]}
out={}
with cf.ThreadPoolExecutor(8) as ex:
    for n,(i,j) in enumerate(ex.map(ask,ids)):
        out[i]=j
        if n%100==0: print(n,flush=True)
json.dump(out,open(outp,'w'))
