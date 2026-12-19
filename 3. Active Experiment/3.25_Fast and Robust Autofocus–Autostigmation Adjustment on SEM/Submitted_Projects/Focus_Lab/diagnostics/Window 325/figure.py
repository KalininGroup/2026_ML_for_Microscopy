"""One static figure from the equal-date outcome table."""
import csv,html,sys
from pathlib import Path
p=Path(__file__).resolve().parent
def read(n):
    with (p/'results'/n).open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
kind=sys.argv[1] if len(sys.argv)>1 else 'wall'
assert kind in ('wall','translated')
a={(r['side'],r['arm']):r for r in read('overall.csv')if r['kind']==kind}
blue='#10314b';teal='#087d75';gold='#bd491a';slate='#455d70'
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="664" viewBox="0 0 1160 664" role="img"><title>Exact stops, wrong stops and exits for paired recorded windows</title>']
def txt(x,y,t,z=17,w=400,col=blue,align='start'):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-family="Arial, Helvetica, sans-serif" font-size="{z}" font-weight="{w}" fill="{col}">{html.escape(t)}</text>')
def rect(x,y,w,h,c):s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
rect(0,0,1160,664,'#fcfcfa')
txt(36,37,'SEM   /   CHALLENGE 3.25      •      25 IMAGES      /      EQUAL WEIGHT PER DATE',15,700,teal)
txt(36,83,'What happens when one travel limit moves?' if kind=='wall' else 'What happens when the entire window shifts?',36,700)
txt(36,116,'Both controllers start at the same physical settings. Only recorded images are available.',20,400,slate)
rect(36,142,1088,1,'#c7d4da')
for i,(k,c) in enumerate([('Exact stop',teal),('Wrong stop','#a5b8c5'),('Exit',gold)]):
    x=335+154*i
    rect(x,166,19,16,c);txt(x+28,180,k,17,600)
for x,t in zip((859,979,1106),('Exact','Wrong','Exit')):txt(x,180,t,16,700,blue,'end')
for j,(side,names,label) in enumerate([('0',('tuned','learn'),'Full grid  /  strict limits'if kind=='wall' else 'Centred  /  strict limits'),('1',('tuned','learn'),'Restricted  /  strict limits'),('1',('safeTuned','safeH'),'Restricted  /  limits known')]):
    y=216+125*j
    txt(36,y,label,18,700,blue)
    for i,arm in enumerate(names):
        r=a[side,arm]
        vals=[float(r[k])for k in ('rate','wrong_rate','exit_rate')]
        assert abs(sum(vals)-100)<1e-8
        yy=y+31+34*i
        txt(56,yy,['Training-selected search','Learned moves + unit search'][i],18,400,slate)
        x=335
        for val,col,xx in zip(vals,[teal,'#a5b8c5',gold],[859,979,1106]):
            rect(x,yy-16,4.35*val,20,col);x+=4.35*val
            txt(xx,yy,f'{val:.2f}%',18,700,slate if col=='#a5b8c5'else col,'end')
    rect(36,y+85,1088,1,'#c7d4da')
txt(36,596,'Strict limits end a run at the first unsupported move. With known limits, both policies can avoid those moves.',17,400,slate)
txt(36,628,('40,110 paired starts' if kind=='wall' else '58,048 paired starts')+'   /   40 volumes   /   7 acquisition dates   /   recorded SEM-FASTGym V1.0 frames',16,600,blue)
s.append('</svg>')
(p/(kind+'.svg')).write_text('\n'.join(s),encoding='utf8')
