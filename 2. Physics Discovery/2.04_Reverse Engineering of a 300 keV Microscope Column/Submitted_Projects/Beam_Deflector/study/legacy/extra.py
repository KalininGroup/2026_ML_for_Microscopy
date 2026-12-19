from common import *
import acquire3 as A
def safe_counts(frame):
    im=frame["image"]
    y,x=np.nonzero(im)
    z=frame["pixel_size_m"]*1000*((x+.5-im.shape[1]/2)+1j*(im.shape[0]/2-y-.5))
    return z,im[y,x].astype(float)

def append(camera,pair,out):
    # Explicit approach resets the sign of every changed lens as on the original sequence.
    camera.set_specimen(False)
    for k in (1,2):
        camera.set_lens(f'c{k}_lens',.98)
        camera.set_lens(f'c{k}_lens',1.)
    for c in pair:
        name=A.lens[c['i']]
        v=c['b']/A.nom[name]['peak_field_T_at_1']
        assert 0<v<2
        step=min(.02,v/2,(2-v)/2)
        coil=A.coils[c['d']]
        camera.set_lens(name,v-c['sign']*step);camera.set_lens(name,v)
        camera.set_deflector(coil,c['a'],0.)
        fr=camera.acquire(exposure_s=.00013,binning=4)
        row=dict(control=c,**A.summary(fr,False));out(row)
        camera.set_deflector(coil,0.,0.);camera.set_lens(name,0.)
