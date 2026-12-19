"""Run the included public 3D example and create a readable local report."""
import argparse, base64, csv, html, io, json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
a=argparse.ArgumentParser(description=__doc__)
a.add_argument("--out",type=Path,default=Path("example-results"))
args=a.parse_args()
out=args.out.resolve()
raw=HERE/"example"/"CryoET020.tiff"
masks=sorted((HERE/"example").glob("*_pred_*.tif"))
if len(masks)!=8:sys.exit("Expected eight masks in the example folder.")
cmd=[sys.executable,str(HERE/"faith.py"),str(raw),"--full","--out",str(out)]
for path in masks:cmd+=["--mask",str(path)]
subprocess.run(cmd,check=True)
def read_csv(name):
    with (out/name).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
rank=read_csv("ranking.csv")
top=rank[0]["file"]
priority=next(r for r in read_csv("review-locations.csv") if r["file"]==top)
x,y,z,edge=[int(priority[k]) for k in ("x","y","z","tile")]
with Image.open(HERE/"example"/top) as f:
    end=min(z+edge,f.n_frames)
    areas=[]
    for iz in range(z,end):
        f.seek(iz);areas.append(np.count_nonzero(np.asarray(f)[y:y+edge,x:x+edge]))
    sec=z+int(np.argmax(areas));f.seek(sec);mask=np.asarray(f).copy()!=0
with Image.open(raw) as f:
    f.seek(sec);v=np.asarray(f).astype("float32")
lo,hi=np.percentile(v,[1,99])
gray=np.uint8(255*np.clip((v-lo)/max(hi-lo,1e-6),0,1))
im=Image.fromarray(gray).convert("RGB")
from scipy.ndimage import binary_erosion
pixels=np.array(im)
pixels[mask&~binary_erosion(mask)]=(61,233,216)
im=Image.fromarray(pixels)
ImageDraw.Draw(im).rectangle((x,y,min(im.width-1,x+edge),min(im.height-1,y+edge)),outline="#ffce62",width=2)
tmp=io.BytesIO();im.save(tmp,format="PNG")
src="data:image/png;base64,"+base64.b64encode(tmp.getvalue()).decode()
order="".join("<li>"+html.escape(r["file"])+"</li>" for r in rank)
(out/"Start-here.html").write_text(f"""<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Faith example results</title>
<style>body{{background:#15201f;color:#f3f1e8;font:17px/1.55 system-ui;margin:auto;padding:22px;max-width:880px}}a{{color:#7ce7d5}}h1{{font:600 42px/1.1 Georgia,serif;margin-bottom:.2em}}h2{{font-size:20px}}img{{width:100%;max-width:390px;image-rendering:pixelated;border-radius:8px}}.row{{display:flex;gap:26px;align-items:start;flex-wrap:wrap}}.gold{{color:#ffce62}}</style>
<h1>Faith audit: CryoET020</h1><p>Eight masks, one 40-section crop. Best boundary-fit score first.</p>
<div class=row><div><img alt="The raw image with cyan mask outlines and a gold review box" src="{src}">
<p>Crop section {sec} · <span class=gold>Gold: first review tile for {html.escape(top)}</span></p></div>
<div><h2>Ranking</h2><ol>{order}</ol><p><a href="ranking.csv">Ranking CSV</a> · <a href="metric-ranks.csv">Separate checks</a> · <a href="review-locations.csv">Review locations</a></p></div></div>
<p>Coordinates are zero-based within the included crop. <a href="https://zenodo.org/records/24830753">Public dataset and reuse terms</a>.</p></html>""",encoding="utf-8")
expected=(HERE/"example"/"expected-ranking.csv").read_text().splitlines()
got=(out/"ranking.csv").read_text().splitlines()
print("Matches the bundled example ranking." if got==expected else "Ranking differs from the bundled expected output.")
print(f"Open {out/'Start-here.html'}")

