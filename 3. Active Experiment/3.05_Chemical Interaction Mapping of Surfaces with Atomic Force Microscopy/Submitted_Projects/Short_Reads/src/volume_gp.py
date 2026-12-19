"""Exact joint GP for the 16 observed surfaces, then common PCHIP in evaluation."""
import numpy as np
from scipy.linalg import cholesky, cho_solve
from gp_xy import kernel


def predict_layers(rows, query):
    """Fit hyperparameters by profile likelihood on observed data only."""
    planes = rows.reshape(16,64,-1)[::-1]
    h = planes[:,0,2]
    if not np.all(planes[:,:,2]==h[:,None]) or not np.all(np.diff(h)>0):
        raise ValueError("expected descending constant-height planes")
    xy = planes[:,:,:2].reshape(-1,2)
    data = planes[:,:,3]
    mu = data.mean(1)
    scale = np.maximum(data.std(1),1e-10)
    y = ((data-mu[:,None])/scale[:,None]).ravel()
    # Compress high-altitude distances. Learn coupling on the observed layers.
    z = np.log1p(h-h.min())[:,None]
    best = np.inf
    for length in (1.2,2.4,4.8,9.6):
        kxy = kernel(xy,xy,length)
        for vertical in (.2,.6,1.8):
            kz = kernel(z,z,vertical)
            cov = kxy*np.repeat(np.repeat(kz,64,0),64,1)
            for nugget in (.001,.05):
                L = cholesky(cov+nugget*np.eye(len(y)),lower=True)
                alpha = cho_solve((L,True),y)
                loss = len(y)*np.log(max(y@alpha/len(y),1e-20))+2*np.log(L.diagonal()).sum()
                if loss < best:
                    best = loss
                    model = length, kz, alpha
    length,kz,alpha = model
    weights = np.repeat(kz,64,axis=0)*alpha[:,None]
    return mu + (kernel(query,xy,length)@weights)*scale


if __name__=="__main__":
    from transient_eval import main
    main(three=True)
