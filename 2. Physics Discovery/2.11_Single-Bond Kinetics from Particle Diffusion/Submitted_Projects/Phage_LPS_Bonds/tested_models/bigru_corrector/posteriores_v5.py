"""Posterior completo de v5; ninguna función de este módulo carga bonds reales.

El núcleo es el mismo forward-backward con mezcla discreta de escalas de v2/v5,
acelerado con numba. Las pruebas comparan TODOS sus estadísticos con el original.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from numba import njit
from comun import read, write, sha, fingerprint

SCALES = np.exp(np.linspace(-.48, .48, 9))
POSITION_COLUMNS = ['track_id', 'frame', 'x_um', 'y_um']

def upstream(repo):
    repo = Path(repo)
    for sub in ['v0_hmm', 'v2_hmm', 'v5_hmm']:
        sys.path.insert(0, str(repo/sub))
    import hmm_v5 as v5
    v5.activar('serie')
    return v5.M

@njit(cache=True)
def _kernel(r2, si, spans, departed, matrices, exit_prob, variance, pi, logprior, statistics):
    n = len(r2); ns, nq, nk = variance.shape
    G = np.zeros((n, nk)); scales = np.zeros(len(spans)); local = np.zeros((n, nk))
    X = np.zeros((ns, nk, nk)); E = np.zeros(nk); P0 = np.zeros(nk)
    W = np.zeros((ns, nq, nk)); R = np.zeros((ns, nq, nk)); We = np.zeros(nq)
    LL = 0.
    for track in range(len(spans)):
        start, end = spans[track]; length = end-start
        a = np.zeros((length, nq, nk)); b = np.zeros((length, nq, nk))
        beta = np.zeros((length, nq, nk)); norm = np.zeros((length, nq))
        lq = logprior.copy()
        for t in range(length):
            group = si[start+t]
            ll = np.zeros((nq, nk))
            max_all = -1e300
            for q in range(nq):
                mx = -1e300
                for k in range(nk):
                    v = variance[group,q,k]
                    val = 0. if t==length-1 else -np.log(2*np.pi*v)-r2[start+t]/(2*v)
                    ll[q,k] = val
                    mx = max(mx, val)
                    max_all = max(max_all, val+logprior[q])
                z = 0.
                for k in range(nk):
                    b[t,q,k] = np.exp(ll[q,k]-mx)
                    pred = pi[k] if t==0 else 0.
                    if t>0:
                        for j in range(nk):pred += a[t-1,q,j]*matrices[si[start+t-1],j,k]
                    a[t,q,k] = pred*b[t,q,k]
                    z += a[t,q,k]
                z = max(z,1e-300); norm[t,q]=z
                for k in range(nk):a[t,q,k]/=z
                lq[q] += mx+np.log(z)
            zlocal=0.
            for k in range(nk):
                for q in range(nq):local[start+t,k]+=np.exp(ll[q,k]+logprior[q]-max_all)
                zlocal+=local[start+t,k]
            for k in range(nk):local[start+t,k]/=zlocal
        for q in range(nq):
            final=0.
            for k in range(nk):
                beta[length-1,q,k]=exit_prob[k] if departed[track] else 1.
                final+=a[length-1,q,k]*beta[length-1,q,k]
            lq[q]+=np.log(max(final,1e-300))
            for t in range(length-2,-1,-1):
                z=0.
                for k in range(nk):
                    val=0.
                    for j in range(nk):val+=matrices[si[start+t],k,j]*b[t+1,q,j]*beta[t+1,q,j]
                    beta[t,q,k]=val;z+=val
                for k in range(nk):beta[t,q,k]/=max(z,1e-300)
        mx=np.max(lq);weights=np.exp(lq-mx);sw=weights.sum();weights/=sw
        LL+=mx+np.log(sw)
        for q in range(nq):
            scales[track]+=weights[q]*SCALES[q]
            if statistics:We[q]+=weights[q]
            for t in range(length):
                z=0.
                for k in range(nk):z+=a[t,q,k]*beta[t,q,k]
                for k in range(nk):
                    g=weights[q]*a[t,q,k]*beta[t,q,k]/max(z,1e-300)
                    G[start+t,k]+=g
                    if statistics:
                        if t==0:P0[k]+=g
                        if t==length-1 and departed[track]:E[k]+=g
                        if t<length-1:
                            W[si[start+t],q,k]+=g
                            R[si[start+t],q,k]+=g*r2[start+t]
                if statistics and t<length-1:
                    den=0.
                    for k in range(nk):
                        for j in range(nk):den+=a[t,q,k]*matrices[si[start+t],k,j]*b[t+1,q,j]*beta[t+1,q,j]
                    for k in range(nk):
                        for j in range(nk):X[si[start+t],k,j]+=weights[q]*a[t,q,k]*matrices[si[start+t],k,j]*b[t+1,q,j]*beta[t+1,q,j]/max(den,1e-300)
    return LL,G,scales,local,X,E,P0,W,R,We

def full_posterior(d, N, th, pi, dt, saltos, M, statistics=False):
    A, exit_prob = M.H.matrices(N, th['kon_c'], th['koff_kdig'], dt, saltos)
    v=M.varianza(N, th, dt, saltos)
    result=_kernel(np.asarray(d['r2'],float),np.searchsorted(saltos,d['s']),np.asarray(d['tramos'],np.int64),np.asarray(d['se_fue'],bool),np.stack([A[int(s)] for s in saltos]),exit_prob,v,np.asarray(pi,float),M.prior_escala(th['sigma_D']),statistics)
    ll,p,e,local,*stats=result
    if not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-8):raise FloatingPointError('Posterior inválido')
    return dict(LL=float(ll),prob=p,escala=e,local=local,moda=p.argmax(1)+1,mediana=(p.cumsum(1)>=.5).argmax(1)+1,**dict(zip(['X','E','P0','W','R','We'],stats)))

def accelerated_e(M):
    def E(d,N,th,pi,dt,saltos,final=False):
        r=full_posterior(d,N,th,pi,dt,saltos,M,statistics=not final)
        return r
    return E

def from_frame(frame, n_frames, M):
    # A DataFrame carrying synthetic targets is reduced explicitly before H.preparar.
    frame=frame[POSITION_COLUMNS].sort_values(['track_id','frame'],kind='stable').reset_index(drop=True)
    if len(frame)==0 or frame.duplicated(['track_id','frame']).any():raise ValueError('Claves vacías/duplicadas')
    if not np.isfinite(frame.to_numpy()).all():raise ValueError('Posiciones no finitas')
    d=M.H.preparar(frame,n_frames)
    if (d['s']<=0).any():raise ValueError('Frames no crecientes')
    return frame,d

def fit_positions(frame, n_frames, dt, M, initial, max_steps=36):
    frame,d=from_frame(frame,n_frames,M)
    old_e,old_start=M.paso_e,M.arranque
    pi=np.array(initial.get('pi',[.95]+[.01]*5),float);pi/=pi.sum()
    th={k:float(initial[k]) for k in M.CLAVES}
    M.paso_e=accelerated_e(M)
    M.arranque=lambda *args:(th.copy(),pi.copy(),True)
    try:
        params,pi,hist,conv,_,saltos=M.ajustar(d,6,dt,max_pasos=max_steps,tol=.2)
    finally:M.paso_e,M.arranque=old_e,old_start
    full=full_posterior(d,6,params,pi,dt,saltos,M)
    return frame,d,dict(**params,pi=pi.tolist(),history=hist,converged=bool(conv)),full

def reconstruct_control(repo, data_root, movie_id, output):
    """Parámetros completos publicados + pi inferida SOLO con posiciones.

    No se reoptimiza la familia de emisión tras ver bonds. Si hay JSON original
    en salidas/v5_completo, se usa exactamente; en otro caso se declara reconstrucción.
    """
    repo=Path(repo);data_root=Path(data_root);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    M=upstream(repo)
    path=data_root/'examples_bonds/tracks'/f'{movie_id}.parquet'
    row=pd.read_csv(data_root/'examples_bonds/movies.csv').set_index('movie_id').loc[movie_id]
    sig=fingerprint(dict(input=sha(path),code=sha(__file__),upstream={s:sha(repo/s) for s in ['v0_hmm/hmm_pelicula.py','v2_hmm/hmm_v2.py','v5_hmm/hmm_v5.py']},comparison=sha(repo/'v5_hmm/resultados/comparacion_emision.csv')))
    if (output/'params.json').exists():
        saved=read(output/'params.json')
        if saved.get('signature')!=sig:raise ValueError('Control cacheado incompatible; usar directorio nuevo')
        return saved
    frame=pd.read_parquet(path,columns=POSITION_COLUMNS)
    frame,d=from_frame(frame,int(row.n_frames),M);saltos=np.unique(d['s'])
    original=repo/f'salidas/v5_completo/examples_bonds/params/{movie_id}.json'
    if original.exists():
        p=read(original);th={k:p[k] for k in M.CLAVES};pi=np.array(p['pi']);origin='original_full_precision'
    else:
        p=pd.read_csv(repo/'v5_hmm/resultados/comparacion_emision.csv').set_index('pelicula').loc[movie_id]
        raw=pd.read_csv(repo/'v5_hmm/resultados/estimaciones_crudas_v5.csv').set_index('movie_id').loc[movie_id]
        th=dict(D_anchor=float(p.D_serie),off=float(p.c_serie),kon_c=float(p.kon_serie),koff_kdig=float(p.suma_serie),sigma_D=float(raw.sigma_D))
        pi=np.array([.95]+[.01]*5);origin='published_parameters_pi_reconstructed'
        for _ in range(30):
            r=full_posterior(d,6,th,pi,float(row.dt_s),saltos,M,True)
            new=np.maximum(r['P0']/r['P0'].sum(),1e-6);new/=new.sum()
            if np.max(abs(new-pi))<1e-9:pi=new;break
            pi=new
    full=full_posterior(d,6,th,pi,float(row.dt_s),saltos,M)
    reference=M.paso_e(d,6,th,pi,float(row.dt_s),saltos,final=True)
    assert np.array_equal(full['mediana'],reference['mediana'])
    assert np.array_equal(full['moda'],reference['moda'])
    assert np.allclose(full['escala'],reference['escala'],atol=1e-10)
    assert np.isclose(full['LL'],reference['LL'],atol=1e-7)
    for name in ['prob','local','escala']:np.save(output/f'{name}.npy',full[name].astype(np.float32))
    frame.to_parquet(output/'positions.parquet',index=False)
    saved=dict(**th,pi=pi.tolist(),movie_id=movie_id,dt_s=float(row.dt_s),n_frames=int(row.n_frames),origin=origin,signature=sig,input_sha256=sha(path),reference_step_E_verified=True,positions=len(frame),loglik=full['LL'])
    write(output/'params.json',saved);return saved
