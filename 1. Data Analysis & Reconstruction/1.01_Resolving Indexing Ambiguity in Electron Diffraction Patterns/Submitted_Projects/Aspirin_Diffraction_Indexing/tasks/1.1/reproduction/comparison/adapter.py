import os, subprocess
from inputs import G, np, dump, sha

def write_stream(path, crystals, obs):
    # Arbitrary pixel pitch in metres; choose camera length to reproduce CAL.
    # Only reciprocal vectors and the reflection list are consumed by ambigator.
    pitch = 55e-6
    energy = 12398.419843320026 / G.LAMBDA
    with path.open('w') as f:
        print(f"""CrystFEL stream format 2.3
Frozen electron diffraction integration; equivalent wavelength metadata
----- Begin geometry file -----
photon_energy = {energy:.12g}
adu_per_eV = 1
clen = {pitch/(G.LAMBDA*G.CAL):.12g}
res = {1/pitch:.12g}
p/min_fs = 0
p/max_fs = 511
p/min_ss = 0
p/max_ss = 511
p/fs = x
p/ss = y
p/corner_x = -255.5
p/corner_y = -255.5
----- End geometry file -----""", file=f)
        edges = np.searchsorted(obs['fidx'], np.arange(len(crystals)+1))
        for i,c in enumerate(crystals):
            print(f"----- Begin chunk -----\nImage filename: {c['frame']}\nEvent: //0\nImage serial number: {i+1}\nphoton_energy_eV = {energy:.12g}\n--- Begin crystal",file=f)
            for label,vec in zip('abc', 10 * G.recip_matrix() @ c['U'].T):
                print(f"{label}star = "+' '.join(format(v,'.12g') for v in vec)+" nm^-1",file=f)
            print("lattice_type = monoclinic\ncentering = P\nunique_axis = b\nReflections measured after indexing\n h k l I sigma(I) peak background fs/px ss/px panel", file=f)
            for j in range(edges[i], edges[i+1]):
                h,k,l=obs['H'][j]
                print(h,k,l,repr(float(obs['I'][j])),repr(float(obs['sig'][j])),0,0,repr(float(obs['x'][j])),repr(float(obs['y'][j])),'p',file=f)
            print("End of reflections\n--- End crystal\n----- End chunk -----", file=f)

def verify(path, crystals, obs):
    j=0
    active=False
    frames=[]
    for line in path.read_text().splitlines():
        if line.startswith('Image filename: '):
            frames.append(line[len('Image filename: '):])
        elif line.startswith(' h k l '):
            active=True
        elif line=='End of reflections':
            active=False
        elif active:
            h,k,l,i,s,_,_,x,y,_=line.split()
            assert frames[-1]==crystals[obs['fidx'][j]]['frame']
            assert list(map(int,(h,k,l)))==obs['H'][j].tolist()
            assert [float(i),float(s),float(x),float(y)]==[obs[a][j] for a in ('I','sig','x','y')]
            j+=1
    assert j==len(obs['H']) and frames==[c['frame'] for c in crystals]
    return dict(frames=len(frames),observations=j,stream_sha256=sha(path),text_exact=['frame','h','k','l','I','sigma','fs','ss'],
                reader='CrystFEL 0.12.0 reads I and sigma via C float; maximum expected absolute cast errors',
                max_float32_abs_error={k:float(np.max(np.abs(obs[k]-obs[k].astype('float32').astype(float)))) for k in ('I','sig')})

def ambigator(out, crystals, obs):
    stream=out/'input.stream'
    write_stream(stream,crystals,obs)
    dump(out/'roundtrip.json',verify(stream,crystals,obs))
    cmd=[os.environ['AMBIGATOR'],str(stream),'-y','2/m_uab','--operator=l,-k,h','-j','1','-n','6','--lowres=100','--highres=0.1','--end-assignments='+str(out/'end.txt')]
    with (out/'ambigator.log').open('w') as log:
        print(' '.join(cmd),file=log,flush=True)
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    a=np.loadtxt(out/'end.txt',dtype=int)
    assert a.shape==(len(crystals),) and np.isin(a,[0,1]).all()
    return a.astype(bool)
