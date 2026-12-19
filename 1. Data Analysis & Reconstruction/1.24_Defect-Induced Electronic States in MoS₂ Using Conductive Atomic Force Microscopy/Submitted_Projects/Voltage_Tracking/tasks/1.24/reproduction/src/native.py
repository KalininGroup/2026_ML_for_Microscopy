"""Decode wave headers, reconcile native and reference voltages, preserve one record per expected scan."""
from pathlib import Path
import csv,re,hashlib,json
import numpy as np
from igor2 import binarywave
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'provenance'; OUT=ROOT/'results'; ROSTER=(24,106,481,563)
def save(file,rows):
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)
def readscan(n):
    w=binarywave.load(str(ROOT/f'inputs/raw/MoS2_{n:04}.ibw'))['wave']
    lab=[v.decode() for v in w['labels'][2] if v]
    return w,lab
def run():
    box=[dict(name=n,box_bytes=size,id='') for n,size in json.loads((ROOT/'roster.json').read_text())]
    rows=[]
    for s,start in enumerate(ROSTER,1):
        for i in range(82):
            n=start+i;name=f'MoS2_{n:04}.ibw';v=(20-i//2)*(.1 if s%2 else -.1)
            raw=[r for r in box if r['name']==name];refs=[r for r in box if r['name'].startswith(name[:-4]+'__')]
            row=dict(scan=n,set=s,field=1+(s>2),sweep='down' if s%2 else 'up',repeat=1+i%2,expected_V=round(v,1),filename=name,box_id=raw[0]['id'] if raw else '',ref_name=refs[0]['name'] if refs else '')
            try:
                assert len(raw)==len(refs)==1
                ref=re.search(r'__(neg|pos)?(\d+)p(\d+)V',refs[0]['name'],re.I)
                rv=float(ref[2]+'.'+ref[3])*(-1 if ref[1]=='neg' else 1)
                f=ROOT/'inputs/raw'/name
                w,lab=readscan(n); h=w['wave_header'];arr=w['wData'];note=dict(l.split(':',1) for l in w['note'].decode('latin1').splitlines() if ':' in l)
                note={k.strip():v.strip() for k,v in note.items()}
                assert arr.shape==(256,256,8) and np.isfinite(arr).all() and len(set(lab))==8
                assert h['bname'].decode()==name[:-4] and f.stat().st_size==int(raw[0]['box_bytes'])
                for ch in ('Current','Height','ZSensor','Deflection'):
                    for direct in ('Trace','Retrace'):assert ch+direct in lab
                bias=float(note['SurfaceVoltage'])
                row.update(status='decoded',sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes=f.stat().st_size,native_V=bias,ref_V=rv,bias_agreement=abs(rv-bias)<.001 and abs(v-bias)<.001,
                    pitch_y_nm=h['sfA'][0]*1e9,pitch_x_nm=h['sfA'][1]*1e9,native_size_nm=float(note['ScanSize'])*1e9,shape='x'.join(map(str,arr.shape)),labels='|'.join(lab),
                    wave_unit=b''.join(h['dataUnits']).decode(),channel4_type=note.get('Channel4DataType',''),current_input=note.get('Current',''),current_unit_source='A: organizer Current channel specification, native setpoints in amps',
                    scan_x_dir=note.get('XScanDirection'),scan_y_dir=note.get('YScanDirection'),scan_angle=note.get('ScanAngle'),scan_rate=note.get('ScanRate'),offset_x_m=note.get('XOffset'),offset_y_m=note.get('YOffset'),date=note.get('Date'),time=note.get('Time'),error='')
            except Exception as e:row.update(status='unavailable_or_invalid',error=repr(e))
            rows.append(row)
    save(P/'native-inventory.csv',rows)
    print([(s,[(r['scan'],r['error']) for r in rows if r['set']==s and r['status']!='decoded'][:10]) for s in range(1,5)])
    if any(r['status']!='decoded' for r in rows):raise ValueError('Missing or invalid native scan')
    print('decoded',sum(r['status']=='decoded' for r in rows),'bias discrepancies',[(r['scan'],r['native_V'],r['expected_V']) for r in rows if r.get('bias_agreement')==False])
if __name__=='__main__':run()
