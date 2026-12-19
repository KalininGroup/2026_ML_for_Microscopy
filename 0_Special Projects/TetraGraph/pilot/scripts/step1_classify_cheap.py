"""Step 1 candidates A (caption rules), B (image statistics), C (CLIP zero-shot). Applied to all 753 figures and scored on the gold set."""
import csv, re, json, sys, os, numpy as np
from PIL import Image
ROOT='/work'; items=[r for r in csv.DictReader(open(ROOT+'/pilot/data/items.csv')) if r['kind']=='fig']
# "(continued)" captions inherit the caption of the earlier figure with the same number
base={}
for r in items:
    k=(r['paper'],r['number'])
    if len(r['caption'])>20 and k not in base: base[k]=r['caption']
for r in items:
    r['cap']=base.get((r['paper'],r['number']),r['caption']) if len(r['caption'])<=20 else r['caption']
SEM_STRICT=re.compile(r'\b(FE-?SEM|E-?SEM|SEM|SEMs|scanning electron|secondary electron|backscatter(ed)? electron|BSE)\b',re.I)
SEM_BROAD=re.compile(r'(micrograph|morpholog|microstructur|fracture surface|fractured surface|cross[- ]section)',re.I)
OTHER=re.compile(r'\b(EDS|EDX|EDAX|spectr\w*|XRD|histogram|distribution|photo\w*|mapping|maps?|TEM|optical|curve|plot|FTIR|schematic)\b',re.I)
MICRO=re.compile(r'\b(TEM|STEM|HRTEM|AFM|optical microscop\w*|tomogra\w*|fluorescen\w*|micrograph\w*|EPMA|CLSM|confocal|microscop\w*|live/dead|staining|EBSD)\b',re.I)
SCHEM=re.compile(r'\b(schematic\w*|diagram|flow ?chart|illustration|procedure|process|set-?up|mechanism|scheme|preparation|fabrication|workflow|route|design|model|layout|configuration)\b',re.I)
PHOTO=re.compile(r'\b(photo\w*|appearance|digital image\w*|specimens?|picture|macroscopic|visual)\b',re.I)
def rule(cap,broad):
    sem=bool(SEM_STRICT.search(cap)) or (broad and bool(SEM_BROAD.search(cap)) and not re.search(r'\b(TEM|optical|tomogra|AFM|fluorescen)',cap,re.I))
    if sem: return 'sem_mixed' if OTHER.search(cap) else 'sem'
    if MICRO.search(cap): return 'other_microscopy'
    if PHOTO.search(cap): return 'photo'
    if SCHEM.search(cap) and not re.search(r'\b(curve|spectr|pattern|XRD|strength|effect of|variation|results?)\b',cap,re.I): return 'schematic'
    return 'graph'
def imgfeat(path):
    im=Image.open(path).convert('RGB'); im.thumbnail((512,512)); a=np.asarray(im).astype(float)
    mx=a.max(2); mn=a.min(2); sat=mx-mn; g=a.mean(2)
    white=(g>235); gray=(sat<18)&(~white)&(g>25)
    gx=np.abs(np.diff(g,axis=1))[:-1,:]; gy=np.abs(np.diff(g,axis=0))[:,:-1]; tex=(gx+gy)[...]>12
    gt=(gray[:-1,:-1]&tex).mean()
    return dict(white=white.mean(),gray=gray.mean(),graytex=gt,color=((sat>40)&~white).mean())
out={}
for r in items:
    p=f"{ROOT}/figure/{r['paper']}/{r['file']}"; f=imgfeat(p)
    out[r['item_id']]=dict(A1=rule(r['cap'],False),A2=rule(r['cap'],True),feat=f,cap=r['cap'])
if '--clip' in sys.argv:
    import torch, open_clip
    model,_,pre=open_clip.create_model_and_transforms('ViT-B-32',pretrained='laion2b_s34b_b79k'); tok=open_clip.get_tokenizer('ViT-B-32'); model.eval()
    prompts={'sem':'a grayscale scanning electron microscope (SEM) image of a material surface','sem_mixed':'a scientific figure combining SEM micrographs with charts, spectra or photographs','other_microscopy':'an optical, fluorescence, TEM or tomography microscope image','graph':'a line chart, bar chart or spectrum plot','schematic':'a schematic diagram or flowchart','photo':'a photograph of specimens or laboratory equipment'}
    with torch.no_grad():
        T=model.encode_text(tok(list(prompts.values()))); T/=T.norm(dim=-1,keepdim=True)
        for i,r in enumerate(items):
            im=pre(Image.open(f"{ROOT}/figure/{r['paper']}/{r['file']}").convert('RGB')).unsqueeze(0)
            I=model.encode_image(im); I/=I.norm(dim=-1,keepdim=True)
            out[r['item_id']]['C']=list(prompts)[int((I@T.T).argmax())]
json.dump(out,open(ROOT+'/pilot/data/step1_cheap.json','w'),ensure_ascii=False)
print('done',len(out))
