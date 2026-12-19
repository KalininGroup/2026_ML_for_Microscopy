import glob,json,numpy as np,tifffile,cv2
from scipy import ndimage as ndi
W=glob.glob('datasets/**/data/Superconducting_Wire/AFM_SEM_EDS/',recursive=True)[0]
t=lambda f: np.nan_to_num(tifffile.imread(W+f).astype(np.float32))
# --- AFM: are the two files the same area?
a60=t('afm_topography_retrace_60um_500px.tif'); a20=t('afm_topography_retrace_20um_500px.tif')
def lev(a):
    y,x=np.mgrid[:a.shape[0],:a.shape[1]]; A=np.c_[x.ravel(),y.ravel(),np.ones(a.size)]
    c=np.linalg.lstsq(A,a.ravel(),rcond=None)[0]; return a-(A@c).reshape(a.shape)
A,B=lev(a60),lev(a20)
sh,resp=cv2.phaseCorrelate(A.astype(np.float64),B.astype(np.float64)); print('AFM shift px',sh,resp)
M=np.float32([[1,0,sh[0]],[0,1,sh[1]]]); Bs=cv2.warpAffine(B,M,(500,500))
m=np.zeros_like(A,bool); m[15:-15,15:-15]=True
print('AFM r',np.corrcoef(A[m],Bs[m])[0,1],'height range um',A.max()-A.min(),'rms diff nm',1000*np.std(A[m]-Bs[m]),'rms height nm',1000*np.std(A[m]))
# --- overview: nominal location of 60 field
J=lambda f: json.load(open(W+f))
def geo(f):
    d=json.load(open(W+f)); out={}
    def walk(d):
        if isinstance(d,dict):
            for k,v in d.items():
                if k in('scan_width_um','scan_height_um','region_origin_x_um','region_origin_y_um'): out[k]=v
                walk(v)
        elif isinstance(d,list):
            for v in d: walk(v)
    walk(d); return out
g7=geo('se_700um_1000px.json'); g6=geo('se_60um_4000px.json'); print(g7,g6)
nb7=t('eds_Nb_700um_1000px.tif'); nb6=t('eds_Nb_60um_1000px.tif'); cu7=t('eds_Cu_700um_1000px.tif'); sn7=t('eds_Sn_700um_1000px.tif')
px7=700/1000; py7=g7['scan_height_um']/1000
for ydir,name in [(1,'y down'),(-1,'y up')]:
    c=(g6['region_origin_x_um']-g7['region_origin_x_um'])/px7
    r=ydir*(g6['region_origin_y_um']-g7['region_origin_y_um'])/py7
    print(name,'nominal 60um UL in overview px (row,col)',round(r),round(c))
np.save('wire_nb7.npy',nb7)
