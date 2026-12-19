"""Build the metric-only reciprocal lattice (no 2*pi); no structure factors.
Run from the project folder: python 02_reciprocal_lattice.py
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def direct_basis(cell):
    a,b,c=(float(cell['length_'+x]) for x in 'abc')
    alpha,beta,gamma=np.deg2rad([cell['angle_'+x] for x in ('alpha','beta','gamma')])
    if min(a,b,c)<=0 or abs(np.sin(gamma))<1e-12:
        raise ValueError('Invalid cell metric')
    cx=c*np.cos(beta)
    cy=c*(np.cos(alpha)-np.cos(beta)*np.cos(gamma))/np.sin(gamma)
    cz2=c*c-cx*cx-cy*cy
    if cz2<=0: raise ValueError('Nonpositive unit-cell volume')
    return np.array([[a,b*np.cos(gamma),cx],[0,b*np.sin(gamma),cy],[0,0,np.sqrt(cz2)]])


def angles(basis):
    unit=basis/np.linalg.norm(basis,axis=0)
    return np.rad2deg(np.arccos(np.clip([unit[:,1]@unit[:,2],unit[:,0]@unit[:,2],unit[:,0]@unit[:,1]],-1,1)))


def lattice(A,B,qmax):
    # h = a dot g, etc.; these bounds include every point within the sphere.
    bounds=np.ceil(np.linalg.norm(A,axis=0)*qmax).astype(int)
    hkl=np.stack(np.meshgrid(*[np.arange(-n,n+1) for n in bounds],indexing='ij'),axis=-1).reshape(-1,3)
    g=hkl@B.T
    q=np.linalg.norm(g,axis=1)
    keep=(q>1e-12)&(q<=qmax+1e-12)
    hkl,g,q=hkl[keep],g[keep],q[keep]
    order=np.argsort(q,kind='stable')
    return hkl[order],g[order],q[order],bounds


def proper_alignment(B,S):
    # Polar rotation of the linear map g -> B S B^-1 g.
    # Residual vectors measure strain-like metric mismatch after this fixed rotation,
    # not after independent orientation refinement on an experimental frame.
    T=B@S@np.linalg.inv(B)
    U,_,Vt=np.linalg.svd(T)
    D=np.diag([1.,1.,np.linalg.det(U@Vt)])
    return U@D@Vt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cell',default='results/cell_metric.json')
    p.add_argument('--spots',default='results/spots.csv')
    p.add_argument('--step01-summary',default='results/summary.json')
    p.add_argument('--out',default='results/step02')
    p.add_argument('--q-max',type=float,default=2.)
    p.add_argument('--calibration',type=float,default=None,help='A^-1 per pixel; defaults to Step 01 summary or 0.00583')
    p.add_argument('--plot-q-max',type=float,default=.65)
    args=p.parse_args(); out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    cal=args.calibration
    if cal is None:
        s=Path(args.step01_summary)
        cal=float(json.loads(s.read_text())['calibration_A^-1_per_px']) if s.exists() else .00583
    if min(cal,args.q_max,args.plot_q_max)<=0: p.error('calibration and q limits must be positive')
    cell=json.loads(Path(args.cell).read_text()); A=direct_basis(cell); B=np.linalg.inv(A).T
    assert np.allclose(A.T@B,np.eye(3),atol=1e-12)
    hkl,g,q,bounds=lattice(A,B,args.q_max)
    # The a/c exchange is metric-pseudosymmetric. Reverse k as well to make it a proper 3D rotation candidate.
    S=np.array([[0,0,1],[0,-1,0],[1,0,0]],dtype=int)
    assert round(np.linalg.det(S))==1 and np.array_equal(S@S,np.eye(3))
    alt=hkl@S.T; ga=alt@B.T; qa=np.linalg.norm(ga,axis=1)
    delta=np.abs(qa-q); R=proper_alignment(B,S)
    residual=np.linalg.norm(ga-g@R.T,axis=1)
    with (out/'reciprocal_lattice.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['h','k','l','gx_A^-1','gy_A^-1','gz_A^-1','g_abs_A^-1','d_A'])
        w.writerows([*idx,*v,r,1/r] for idx,v,r in zip(hkl,g,q))
    with (out/'ambiguity_sensitivity.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['h','k','l','h_alt','k_alt','l_alt','g_abs_A^-1','g_alt_abs_A^-1','delta_g_radial_A^-1','delta_radial_px_equivalent','fixed_rotation_residual_A^-1','fixed_rotation_residual_px_equivalent','alt_inside_qmax'])
        for i in np.argsort(-delta,kind='stable'):
            w.writerow([*hkl[i],*alt[i],q[i],qa[i],delta[i],delta[i]/cal,residual[i],residual[i]/cal,int(qa[i]<=args.q_max+1e-12)])
    exp=[]
    if Path(args.spots).exists():
        with open(args.spots,newline='') as f:
            exp=[float(row['q_abs_A^-1']) for row in csv.DictReader(f)]
    summary={'cell':cell,'direct_basis_columns_A':A.tolist(),'reciprocal_basis_columns_A^-1':B.tolist(),'direct_metric_A^2':(A.T@A).tolist(),'reciprocal_metric_A^-2':(B.T@B).tolist(),'cell_volume_A^3':float(np.linalg.det(A)),'reciprocal_lengths_A^-1':np.linalg.norm(B,axis=0).tolist(),'reciprocal_angles_deg':angles(B).tolist(),'q_max_A^-1':args.q_max,'minimum_d_A':1/args.q_max,'calibration_A^-1_per_px':cal,'hkl_enumeration_bounds':bounds.tolist(),'lattice_points_excluding_origin':len(q),'includes_friedel_pairs':True,'ambiguity_operator':S.tolist(),'fixed_alignment_rotation':R.tolist(),'radial_delta_px_quantiles':dict(zip(['min','median','p95','max'],np.quantile(delta/cal,[0,.5,.95,1]).tolist())),'metric_sensitivity_counts':{str(x):int(np.sum(delta/cal>=x)) for x in [.1,.25,.5,1.]},'experimental_spot_count':len(exp),'experimental_max_projected_q_A^-1':max(exp) if exp else None,'warning':'Full reciprocal lattice; no extinction filtering or simulated intensities. Radial and fixed-rotation differences are theoretical reciprocal-space sensitivities, not observed detector separations or indexing confidence. Projected q is not full 3D q.'}
    (out/'reciprocal_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    # 3D view limited for readability; color encodes radial sensitivity, never intensity.
    vis=q<=min(args.plot_q_max,args.q_max)
    fig=plt.figure(figsize=(10,8),layout='constrained');ax=fig.add_subplot(111,projection='3d')
    sc=ax.scatter(*g[vis].T,c=delta[vis]/cal,s=13,cmap='viridis',depthshade=False)
    ax.scatter(0,0,0,c='red',marker='+',s=90)
    for j,name in enumerate(['a*','b*','c*']):
        v=B[:,j];ax.quiver(0,0,0,*v,color='black',linewidth=1.8);ax.text(*(v*1.2),name,fontsize=10)
    ax.set(xlabel='gx (1/A)',ylabel='gy (1/A)',zlabel='gz (1/A)',title=f'Metric-only reciprocal lattice | g <= {min(args.plot_q_max,args.q_max):.2f} 1/A')
    ax.set_box_aspect((1,1,1)); lim=min(args.plot_q_max,args.q_max); ax.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim))
    fig.colorbar(sc,ax=ax,shrink=.65,label='Radial difference under a/c exchange (pixel equivalent)');fig.savefig(out/'reciprocal_3d.png',dpi=160);plt.close(fig)
    # 2D h0l section: sensitivity across index pairs, not an experimental image.
    sel=(hkl[:,1]==0)&(q<=min(args.plot_q_max,args.q_max))
    fig,ax=plt.subplots(figsize=(8,7),layout='constrained');sc=ax.scatter(g[sel,0],g[sel,2],c=delta[sel]/cal,cmap='viridis',s=45)
    ax.scatter(0,0,c='red',marker='+',s=100)
    for idx,v in zip(hkl[sel],g[sel]):
        if abs(idx[0])+abs(idx[2])<=3: ax.annotate(f'{idx[0]} 0 {idx[2]}',(v[0],v[2]),xytext=(3,4),textcoords='offset points',fontsize=7)
    ax.set(xlabel='gx (1/A)',ylabel='gz (1/A)',title='h0l section | radial sensitivity of the pseudo-symmetry');ax.set_aspect('equal');ax.grid(alpha=.2)
    fig.colorbar(sc,ax=ax,label='Radial difference (pixel equivalent)');fig.savefig(out/'h0l_sensitivity.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained');ax.scatter(q,delta/cal,s=3,alpha=.25);ax.set(xlabel='Full reciprocal vector length (1/A)',ylabel='Radial difference (pixel equivalent)',title='Theoretical discrimination of a/c alternatives');ax.grid(alpha=.2);fig.savefig(out/'ambiguity_sensitivity.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,indent=2));print(f'Wrote outputs to {out}')

if __name__=='__main__': main()
