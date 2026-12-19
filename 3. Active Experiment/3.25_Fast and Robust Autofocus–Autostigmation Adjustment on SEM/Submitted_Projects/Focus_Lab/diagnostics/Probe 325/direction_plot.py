"""Plot a disclosed post-hoc subgroup and its complement from the locked records."""
from pathlib import Path
import csv,gzip
from html import escape
w=Path(__file__).parent
ink='#102f44';green='#00685d';orange='#ad4024';gray='#455e70'
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="685" viewBox="0 0 1180 685" role="img"><title>Effect of the reconstructed probe on focus commands, after scoring</title><rect width="1180" height="685" fill="#fbfcfc"/><g font-family="Segoe UI,Arial,sans-serif">']
def txt(x,y,s,size=18,c=ink,b=400,align='start'):
    out.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{c}" font-weight="{b}">{escape(str(s))}</text>')
def rect(x,y,l,h,c):
    out.append(f'<rect x="{x}" y="{y}" width="{l}" height="{h}" rx="3" fill="{c}"/>')
rect(38,23,1104,4,green)
txt(38,60,'TRAVEL LIMITS     /     EXPLORATORY CHECK     /     FOCUS DIRECTION',17,green,650)
txt(38,101,'Where did the outward focus moves go?',34,ink,700)
txt(38,136,'Each square is a start at focus +3. The number is the signed focus command. Negative moves approach zero.',19,gray)
for j,(v,draw) in enumerate([(21,-1),(21,0),(24,-1),(24,0)]):
    with gzip.open(w/'results'/f'vol_{v}-first.csv.gz','rt') as f:
        cells={(int(r['x']),int(r['y'])):int(r['jz'])for r in csv.DictReader(f)if int(r['draw'])==draw and int(r['z'])==3}
    assert len(cells)==49
    x=40+j*281
    txt(x,184,'Vol. '+str(v)+' · '+('recorded' if draw==-1 else 'simulated'),20,ink,650)
    for (a,b),c in cells.items():
        xx=x+(a+3)*35;yy=201+(3-b)*35
        rect(xx,yy,32,32,orange if c>0 else green if c<0 else '#e4ebed')
        txt(xx+16,yy+22,('+' if c>0 else '')+str(c).replace('-','−'),16,'#ffffff' if c else ink,600,'middle')
    txt(x,476,str(sum(c>0 for c in cells.values()))+' of 49 moved outward',17,ink,600)
for i,(c,t) in enumerate([(orange,'Outward'),(green,'Inward'),('#dce5e9','No focus move')]):
    x=[40,193,338][i];rect(x,500,18,18,c);txt(x+27,515,t,17,gray)
txt(1131,515,'X increases rightward. Y increases upward.',17,gray,400,'end')
rect(38,541,1104,104,'#e6f0ef')
txt(54,573,'These views were selected after scoring. Both are from 8 October.',21,ink,650)
txt(54,604,'Across all dates the number of outward commands fell from 260 to 41 out of 3,424 starts.',19,ink)
txt(54,631,'Excluding 8 October, the corresponding counts were 35 and 34 out of 2,738.',19,ink)
txt(40,672,'SEM-FASTGym V1.0 · Zhang et al. · CC BY 4.0 · Primary noise draw · This panel shows focus only, not the full three-axis error.',15,gray)
(w/'Focus moves.svg').write_text(''.join(out)+'</g></svg>',encoding='utf-8')

