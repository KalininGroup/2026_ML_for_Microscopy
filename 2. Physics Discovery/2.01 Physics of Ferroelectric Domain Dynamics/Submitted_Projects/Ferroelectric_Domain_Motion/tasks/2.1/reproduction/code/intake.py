"""Verify the organizer inventory and reconstruct the retrace channels from native waves."""
from pathlib import Path
import hashlib, io, json, zipfile
import numpy as np
import pandas as pd
from igor2 import binarywave

ROOT = Path(__file__).resolve().parents[1]
I, P, C = (ROOT / p for p in ('inputs','provenance','cache'))
C.mkdir(exist_ok=True)
def digest(b): return hashlib.sha256(b).hexdigest()

def main():
    expected = {
        "pfm_series_metadata.csv": "a688b70e5442dea9ac840ea06ba9be3d1b26a02c05b107feae0341b72ca79440",
        "CC Series.zip": "2bdec1f9ba38ac4d1728247170277b429526cd8b7cb1b0878c22622c4f48e306",
        "HH Series.zip": "4c0d7b1d56196de3c97a439f902cb682df44f1fd6dfece61f921185ee205caec",
        "DD Series.zip": "e2c96e4f0f3a6330228a1c72ee1feb7f554fed7ec5d3ff90b88d09a1db9c71dd"
}
    for name, sha in expected.items():
        if digest((I / name).read_bytes()) != sha:
            raise ValueError(f'Wrong input checksum for {name}')
    meta = pd.read_csv(I/'pfm_series_metadata.csv')
    members, rows = [], []
    for p in (I/name for name in expected if name.endswith('.zip')):
        tag = p.name[:2]
        frames = meta.loc[meta.series==tag].reset_index(drop=True)
        with zipfile.ZipFile(p) as z:
            filenames = {}
            for entry in z.infolist():
                raw=z.read(entry)
                name=Path(entry.filename).name
                use=name in set(frames.filename) and not entry.filename.startswith('__MACOSX/')
                members.append(dict(series=tag,path=entry.filename,bytes=len(raw),sha256=digest(raw),used=use))
                if use:
                    assert name not in filenames
                    filenames[name]=entry.filename
            assert set(filenames)==set(frames.filename)
            arrays = {role:[] for role in ['height','phase','amplitude']}
            for r in frames.itertuples():
                wave=binarywave.load(io.BytesIO(z.read(filenames[r.filename])))['wave']
                labels=[s.decode('latin1') for s in wave['labels'][2][1:]]
                note={key.strip():value.strip() for line in wave['note'].decode('latin1').split('\r') if ':' in line for key,value in [line.split(':',1)]}
                for key in ['Seconds','TipVoltage','SurfaceVoltage','ScanPoints','ScanLines','ScanAngle','ScanRate','ScanSize','ImageFrameTime']:
                    assert abs(float(note[key])-float(getattr(r,key)))<1e-8, (tag,r.frame,key)
                data=wave['wData']
                assert data.shape[:2]==(r.ScanPoints,r.ScanLines)
                h=wave['wave_header']
                assert all(b''.join(dim)==b'm' for dim in h['dimUnits'][:2])
                dx,dy=h['sfA'][:2]*1e9
                assert np.allclose([dx*(r.ScanPoints-1),dy*(r.ScanLines-1)],float(note['ScanSize'])*1e9)
                for role in arrays:
                    j,=[k for k,s in enumerate(labels) if s.startswith(role.capitalize()+'Retrace')]
                    arrays[role].append(data[:,:,j].T.astype('f'))
                rows.append(dict(series=tag,frame=r.frame,filename=r.filename,channels='|'.join(labels),
                                 x_step_nm=dx,y_step_nm=dy,volts=r.TipVoltage,seconds=r.Seconds,
                                 elapsed_s=r.t_meas_s,angle_deg=r.ScanAngle,nx=r.ScanPoints,ny=r.ScanLines))
            for role,imgs in arrays.items(): np.save(C/f'{tag}_{role}.npy',np.stack(imgs))
    pd.DataFrame(members).to_csv(P/'archive-members.csv',index=False)
    pd.DataFrame(rows).sort_values(['series','frame']).to_csv(P/'native-frames.csv',index=False)
if __name__=='__main__': main()
