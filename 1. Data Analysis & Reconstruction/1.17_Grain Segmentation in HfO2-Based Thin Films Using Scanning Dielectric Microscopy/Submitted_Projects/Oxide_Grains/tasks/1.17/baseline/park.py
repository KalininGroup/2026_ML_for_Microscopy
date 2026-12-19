import tifffile, struct, numpy as np
def w(b): return b.decode('utf-16-le',errors='replace').split('\x00')[0]
def load_park(f):
    with tifffile.TiffFile(f) as t:
        tg=t.pages[0].tags
        hdr=tg[50435].value; raw=tg[50434].value
    o=0
    def rd(fmt):
        nonlocal o
        v=struct.unpack_from('<'+fmt,hdr,o); o+=struct.calcsize('<'+fmt); return v if len(v)>1 else v[0]
    h={}
    h['image_type']=rd('i'); h['source']=w(hdr[o:o+64]); o+=64; h['mode']=w(hdr[o:o+16]); o+=16
    h['lpf']=rd('d'); h['autoflatten']=rd('i'); h['actrack']=rd('i'); h['w']=rd('i'); h['h']=rd('i')
    h['angle']=rd('d'); h['sine']=rd('i'); h['overscan']=rd('d'); h['fast']=rd('i'); h['slow']=rd('i'); h['xyswap']=rd('i')
    h['xsize_um']=rd('d'); h['ysize_um']=rd('d'); h['xoff']=rd('d'); h['yoff']=rd('d'); h['rate_hz']=rd('d'); h['setpoint']=rd('d')
    h['sp_unit']=w(hdr[o:o+16]); o+=16
    h['tipbias']=rd('d'); h['samplebias']=rd('d'); h['gain']=rd('d'); h['zscale']=rd('d'); h['zoff']=rd('d')
    h['unit']=w(hdr[o:o+16]); o+=16
    h['dmin']=rd('i'); h['dmax']=rd('i'); h['davg']=rd('i'); h['compression']=rd('i'); h['log']=rd('i'); h['square']=rd('i')
    n=h['w']*h['h']; bpp=len(raw)//n
    dt={2:'<i2',4:'<f4'}[bpp]
    a=np.frombuffer(raw,dtype=dt).reshape(h['h'],h['w']).astype(np.float64)
    a=a*h['gain']*h['zscale']+h['zoff']
    h['bytes_per_px']=bpp
    return a[::-1],h
if __name__=='__main__':
    import glob,sys
    for f in sorted(glob.glob('d117/repo/2026_SKKU_Hackathon/Hackathon/*/Position 1/SDM/*.tiff')):
        a,h=load_park(f)
        print(f.split('Hackathon/')[-1]); print('   ',{k:h[k] for k in ('source','mode','w','h','xsize_um','ysize_um','unit','gain','zscale','bytes_per_px','rate_hz')}, 'min %.4g max %.4g std %.4g'%(a.min(),a.max(),a.std()))
