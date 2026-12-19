"""Fixed feature and model definitions. The learner only sees the supplied train IDs."""
import numpy as np
import cv2 as cv
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.special import expit
from margin import margin_map

cv.setNumThreads(1)
N=256
MODES={'low':('bse_low',),'pair':('bse_low','se_low'),'high':('bse_high',)}
def base(image):
    x=cv.resize(image.astype('float32'),(N,N),interpolation=cv.INTER_AREA)
    y=cv.GaussianBlur(x,(0,0),1.5)
    q05,q15,q85,q95=np.percentile(y,[5,15,85,95])
    center=(q15+q85)/2
    scale=max(1.,q85-q15)
    yy=(x-center)/scale
    margin=margin_map(image)
    feats=[np.clip(margin,-1.5,1.5),np.clip(yy,-2,2),np.clip((y-q05)/max(1.,q95-q05),0,1)]
    # Membership relative to both global and local contrast. No coordinates, IDs or GT.
    for s in (1.,3.,9.):
        g=cv.GaussianBlur(yy,(0,0),s)
        res=yy-g
        std=np.sqrt(cv.GaussianBlur(np.square(res),(0,0),s))
        grad=cv.magnitude(cv.Sobel(g,cv.CV_64F,1,0),cv.Sobel(g,cv.CV_64F,0,1))*s/8
        feats += [np.clip(g,-2,2),np.clip(res,-1,1),np.clip(std,0,1.5),np.clip(grad,0,1.5)]
    for r in (3,12):
        el=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2)
        p=cv.GaussianBlur(yy,(0,0),1.)
        lower=cv.erode(p,el);upper=cv.dilate(p,el)
        feats.extend([np.clip(lower,-2,2),np.clip(upper,-2,2),(p-lower)/np.maximum(upper-lower,.01)])
    return np.stack(feats,axis=2).reshape(-1,len(feats)).astype('float32')
def combine(views):
    if len(views)==1:return views[0]
    x,y=views
    a=x[:,0];b=y[:,0]
    return np.column_stack([x,y,np.maximum(a,b),np.minimum(a,b),a+b,np.abs(a-b)])
def train_models(ids,xt,yt):
    rng=np.random.default_rng(17)
    xs=[];ys=[]
    for name in sorted(ids):
        pts=rng.choice(N*N,4096,replace=False)
        xs.append(xt[name][pts])
        ys.append(yt[name][pts])
    x=np.concatenate(xs);y=np.concatenate(ys)
    return {'Logit':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500)).fit(x,y),
            'HistGB':HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1,
            early_stopping=False,random_state=17).fit(x,y)}
def fixed(views):
    z=views[0][:,0] if len(views)==1 else np.mean([np.clip(v[:,0],-1.,1.) for v in views],axis=0)
    return expit(-6*z)
def predict_all(views,models):
    # A simple majority is included, even when it disagrees with the two alternatives.
    x=combine(views)
    pred={'Fixed':fixed(views)}
    pred.update({n:m.predict_proba(x)[:,1] for n,m in models.items()})
    pred['Vote3']=np.median(np.stack(list(pred.values())),axis=0)
    return pred
def mask(p):
    return np.repeat(np.repeat(p.reshape(N,N)>.5,4,0),4,1)
def desc(p):
    # In percentage points. Confidence indicators are not calibrated probabilities.
    return dict(fraction=(p>.5).mean(),soft=p.mean(),sensitivity=50*((p>.35).mean()-(p>.65).mean()),
                soft_gap=100*abs(p.mean()-(p>.5).mean()))

