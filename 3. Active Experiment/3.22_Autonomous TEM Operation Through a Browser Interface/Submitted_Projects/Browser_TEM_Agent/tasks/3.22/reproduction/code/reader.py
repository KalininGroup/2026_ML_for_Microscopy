"""Read the simulator's visible report and panel from a 1280 x 800 screen."""
import io
import re
import subprocess
from PIL import ImageOps, Image

def recognize(image, box, psm=6, table=False):
    gray = ImageOps.autocontrast(image.crop(box).convert("L"))
    gray = ImageOps.invert(gray.resize((gray.width*3,gray.height*3),Image.Resampling.BICUBIC))
    buf=io.BytesIO()
    gray.save(buf,format="PNG")
    command=["tesseract","stdin","stdout","--psm",str(psm)]
    if table:
        command.append("tsv")
    return subprocess.run(command,input=buf.getvalue(),capture_output=True,check=True).stdout.decode()

def report(image, box=(19,487,370,566)):
    s=recognize(image,box)
    goals=re.search(r'Goals\s*[:;]\s*([012])\s*/\s*2',s,re.I)
    focus=re.search(r'Scherzer focus\s*\(\s*(-\s*\d+)\s*\+\s*/\s*-\s*(\d+)\s*nm',s,re.I)
    spread=re.search(r'Spread for coherence.*?<\s*([0-9.]+)\s*mrad',s,re.I|re.S)
    return dict(text=s,goals=int(goals[1]) if goals else None,
                focus_goal=[int(focus[1].replace(' ','')),int(focus[2])] if focus else None,
                alpha_max=float(spread[1]) if spread else None)

def panel_row(image, name):
    import csv
    box=(12,97,320,472)
    data=recognize(image,box,table=True)
    for row in csv.DictReader(io.StringIO(data),delimiter='\t'):
        if row['text'].upper().startswith(name) and int(row['left'])<45:
            y=round(box[1]+(float(row['top'])+float(row['height'])/2)/3)
            return y
    return None

def physical_focus(image,y):
    # Crop only the signed numeric readout and unit. A missing minus sign is
    # never inferred from the report.
    def number(text):
        match=re.fullmatch(r'\s*([+-]?\s*\d+(?:\.\d+)?)\s*nm\s*',text)
        if match:
            return float(match[1].replace(' ',''))
        return None
    first=number(recognize(image,(121,y-9,229,y+10),7))
    # This operator starts at zero and moves the physical control in measured
    # 5 nm detents. When the rasterized slashed zero reads as an eight, obtain
    # a second reading at a different scale. Never round a reading onto a detent.
    if first is not None and first % 5 == 0:
        return first
    crop=image.crop((121,y-10,229,y+11)).convert('L')
    crop=ImageOps.autocontrast(crop.resize((216,42),Image.Resampling.BICUBIC))
    crop=ImageOps.expand(ImageOps.invert(crop),12,fill=255)
    buffer=io.BytesIO()
    crop.save(buffer,format='PNG')
    alt=subprocess.run(['tesseract','stdin','stdout','--psm','7'],input=buffer.getvalue(),
                       capture_output=True,check=True)
    second=number(alt.stdout.decode())
    return second if second is not None and second % 5 == 0 else None

def confirmed(report_data, focus_nm):
    goal=report_data['focus_goal']
    return bool(report_data['goals']==2 and goal and report_data['alpha_max']==0.1
                and focus_nm is not None and abs(focus_nm-goal[0])<=goal[1]
                and re.search(r'\[\s*[xX]\s*\]\s*Scherzer',report_data['text'])
                and re.search(r'\[\s*[xX]\s*\]\s*Spread',report_data['text']))
