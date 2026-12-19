// Tapping-mode (AM-AFM) twin kernel. SIMULATED. Units: nm, us, nN.  mass nN us^2/nm (k nN/nm). Round 2 code.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static uint64_t rs[2];
static uint64_t rnext(void){uint64_t s1=rs[0];const uint64_t s0=rs[1];rs[0]=s0;s1^=s1<<23;rs[1]=s1^s0^(s1>>18)^(s0>>5);return rs[1]+s0;}
static double runif(void){return ((rnext()>>11)+0.5)*(1.0/9007199254740992.0);}
static int hasg=0; static double gsave=0;
static double rgauss(void){ if(hasg){hasg=0;return gsave;} double u=runif(),v=runif(); double r=sqrt(-2*log(u)); gsave=r*sin(6.283185307179586*v); hasg=1; return r*cos(6.283185307179586*v);}
static void seed_rng(uint64_t sd){ rs[0]=sd*0x9E3779B97F4A7C15ULL+1; rs[1]=(sd^0xD1B54A32D192ED03ULL)*0xBF58476D1CE4E5B9ULL+7; for(int i=0;i<20;i++) rnext(); hasg=0;}
static inline double interp2(const double*h,int nx,int ny,double ds,double pad,double x,double y){
  double gx=(x+pad)/ds, gy=(y+pad)/ds;
  if(gx<0)gx=0; if(gy<0)gy=0; if(gx>nx-1.001)gx=nx-1.001; if(gy>ny-1.001)gy=ny-1.001;
  int i=(int)gx, j=(int)gy; double fx=gx-i, fy=gy-j; const double*p=h+(size_t)j*nx+i;
  return (1-fy)*((1-fx)*p[0]+fx*p[1])+fy*((1-fx)*p[nx]+fx*p[nx+1]);
}
// force params: R, Es, Hm (nN nm), a0, eta
typedef struct { double R,Es,H,a0,eta,Fadh,A43; } FP;
static inline double fts_side(const FP*f,double g,double xdot,int in_c){
  if(!in_c){ if(g<0.1*f->a0) g=0.1*f->a0; return -f->H*f->R/(6.0*g*g); }
  double d=f->a0-g; if(d<=0.0) return -f->Fadh;
  double sq=sqrt(d*f->R);
  return -f->Fadh + f->A43*d*sqrt(d) - f->eta*sq*xdot;
}
static inline double fts(const FP*f,double g,double xdot){
  return fts_side(f,g,xdot,g<f->a0);
}
static inline void rk4_side(const FP*f,double*xp,double*vp,double t,double h,double goff,double k,double c,double m,double Fd,double om,int in_c,double*dEd){
  double x=*xp,v=*vp;
  double f1=fts_side(f,goff+x,v,in_c), k1x=v, k1v=(-k*x-c*v+f1+Fd*cos(om*t))/m;
  double x2=x+0.5*h*k1x, v2=v+0.5*h*k1v, t2=t+0.5*h;
  double f2=fts_side(f,goff+x2,v2,in_c), k2x=v2, k2v=(-k*x2-c*v2+f2+Fd*cos(om*t2))/m;
  double x3=x+0.5*h*k2x, v3=v+0.5*h*k2v;
  double f3=fts_side(f,goff+x3,v3,in_c), k3x=v3, k3v=(-k*x3-c*v3+f3+Fd*cos(om*t2))/m;
  double x4=x+h*k3x, v4=v+h*k3v, t4=t+h;
  double f4=fts_side(f,goff+x4,v4,in_c), k4x=v4, k4v=(-k*x4-c*v4+f4+Fd*cos(om*t4))/m;
  *xp=x+h/6.0*(k1x+2*k2x+2*k3x+k4x); *vp=v+h/6.0*(k1v+2*k2v+2*k3v+k4v);
  if(dEd) *dEd=-(h/6.0)*(f1*k1x+2*f2*k2x+2*f3*k3x+f4*k4x);
}
static inline void rk4step_ev(const FP*f,double*xp,double*vp,double t,double h,double goff,double k,double c,double m,double Fd,double om,double*dEd,int depth);
static void rk4_cross(const FP*f,double*xp,double*vp,double t,double h,double goff,double k,double c,double m,double Fd,double om,double*dEd,double xt,double vt,double ed_plain,int depth){
  double x0=*xp, v0=*vp, g0=goff+x0, g1=goff+xt;
  int s0=(g0<f->a0)?1:0, s1=(g1<f->a0)?1:0;
  if(s0==s1){
    if(depth<3){
      double e1=0,e2=0;
      rk4step_ev(f,xp,vp,t,0.5*h,goff,k,c,m,Fd,om,dEd?&e1:NULL,depth+1);
      rk4step_ev(f,xp,vp,t+0.5*h,0.5*h,goff,k,c,m,Fd,om,dEd?&e2:NULL,depth+1);
      if(dEd) *dEd=e1+e2;
      return;
    }
    *xp=xt; *vp=vt; if(dEd) *dEd=ed_plain; return;
  }
  double lo=0.0, hi=1.0, th=(f->a0-g0)/(g1-g0);
  if(th<1e-4) th=1e-4; if(th>1.0-1e-4) th=1.0-1e-4;
  double xm=x0, vm=v0, e1=0.0, e2=0.0;
  for(int it=0;it<5;it++){
    xm=x0; vm=v0; rk4_side(f,&xm,&vm,t,th*h,goff,k,c,m,Fd,om,s0,NULL);
    double gm=goff+xm, err=gm-f->a0;
    if(fabs(err)<1e-11) break;
    if((s0==0 && err>0.0) || (s0==1 && err<0.0)) lo=th; else hi=th;
    double thn=(fabs(vm*h)>1e-12 && (s0 || gm>0.5*f->a0))?(th-err/(vm*h)):0.5*(lo+hi);
    if(thn<=lo || thn>=hi) thn=0.5*(lo+hi);
    th=thn;
  }
  xm=x0; vm=v0;
  rk4_side(f,&xm,&vm,t,th*h,goff,k,c,m,Fd,om,s0,dEd?&e1:NULL);
  rk4_side(f,&xm,&vm,t+th*h,(1.0-th)*h,goff,k,c,m,Fd,om,s1,dEd?&e2:NULL);
  *xp=xm; *vp=vm; if(dEd) *dEd=e1+e2;
}
static inline void rk4step_ev(const FP*f,double*xp,double*vp,double t,double h,double goff,double k,double c,double m,double Fd,double om,double*dEd,int depth){
  double x=*xp, v=*vp, a0=f->a0;
  double g1=goff+x; int c1=(g1<a0);
  double f1=fts_side(f,g1,v,c1), k1x=v, k1v=(-k*x-c*v+f1+Fd*cos(om*t))/m;
  double x2=x+0.5*h*k1x, v2=v+0.5*h*k1v, t2=t+0.5*h, g2=goff+x2; int c2=(g2<a0);
  double f2=fts_side(f,g2,v2,c2), k2x=v2, k2v=(-k*x2-c*v2+f2+Fd*cos(om*t2))/m;
  double x3=x+0.5*h*k2x, v3=v+0.5*h*k2v, g3=goff+x3; int c3=(g3<a0);
  double f3=fts_side(f,g3,v3,c3), k3x=v3, k3v=(-k*x3-c*v3+f3+Fd*cos(om*t2))/m;
  double x4=x+h*k3x, v4=v+h*k3v, t4=t+h, g4=goff+x4; int c4=(g4<a0);
  double f4=fts_side(f,g4,v4,c4), k4x=v4, k4v=(-k*x4-c*v4+f4+Fd*cos(om*t4))/m;
  double xt=x+h/6.0*(k1x+2*k2x+2*k3x+k4x), vt=v+h/6.0*(k1v+2*k2v+2*k3v+k4v);
  int cn=(goff+xt<a0);
  double ed=dEd?-(h/6.0)*(f1*k1x+2*f2*k2x+2*f3*k3x+f4*k4x):0.0;
  if(c1==c2 && c1==c3 && c1==c4 && c1==cn){ *xp=xt; *vp=vt; if(dEd) *dEd=ed; return; }
  rk4_cross(f,xp,vp,t,h,goff,k,c,m,Fd,om,dEd,xt,vt,ed,depth);
}
// ---- steady oscillator at fixed base height zc over a flat surface (h=0). state in/out: st[0]=x, st[1]=v, st[2]=t.
// P: 0 dt 1 m 2 k 3 om0 4 Q 5 om 6 Fd 7 R 8 Es 9 H 10 a0 11 eta
// out: 0 A 1 phi_lag 2 E_dis_per_cycle 3 gap_min 4 Fpeak 5 Fmean 6 x_mean 7 A_max-based(half p2p)
int osc_run(const double*P,double zc,double*st,int nper,double*out){
  double dt=P[0],m=P[1],k=P[2],om0=P[3],Q=P[4],om=P[5],Fd=P[6]; FP f; f.R=P[7];f.Es=P[8];f.H=P[9];f.a0=P[10];f.eta=P[11]; f.Fadh=f.H*f.R/(6*f.a0*f.a0); f.A43=4.0/3.0*f.Es*sqrt(f.R);
  double T=2*M_PI/om; int nst=(int)ceil(T/dt); double h=T/nst; double c=m*om0/Q;
  double x=st[0],v=st[1],t=st[2];
  double I=0,Qs=0,Ed=0,gmin=1e300,Fp=-1e300,Fm=0,xs=0,xmax=-1e300,xmin=1e300; long cnt=0;
  for(int p=0;p<nper;p++) for(int s=0;s<nst;s++){
    double dEd=0.0; rk4step_ev(&f,&x,&v,t,h,zc,k,c,m,Fd,om,&dEd,0); t+=h;
    double F2=fts(&f,zc+x,v); Ed+=dEd;
    I+=2*x*cos(om*t)*h; Qs+=2*x*sin(om*t)*h; if(zc+x<gmin)gmin=zc+x; if(F2>Fp)Fp=F2; Fm+=F2; xs+=x; cnt++; if(x>xmax)xmax=x; if(x<xmin)xmin=x;
  }
  double Tm=nper*T; I/=Tm; Qs/=Tm;
  out[0]=sqrt(I*I+Qs*Qs); out[1]=atan2(Qs,I); out[2]=Ed/nper; out[3]=gmin; out[4]=Fp; out[5]=Fm/cnt; out[6]=xs/cnt; out[7]=0.5*(xmax-xmin);
  st[0]=x;st[1]=v;st[2]=t; return 0;
}
// ---- frame scan
// P: 0 L 1 v(nm/us) 2 dt 3 m 4 k 5 om0 6 Q 7 om 8 Fd 9 R 10 Es 11 H 12 a0 13 eta 14 A_sp 15 Ki(1/us) 16 Kp 17 omz(rad/us) 18 zeta 19 tau_d(us) 20 tau_lp(us)
// 21 noise_x(nm rms in a 500 kHz band) 22 vx 23 vy 24 vz (nm/us) 25 tau_th(us,0 none) 26 t0(us) 27 pad 28 ds 29 seed 30 line_skip(us) 31 gap0 (nm free gap above oscillation) 32 preroll_max(us) 33 A_free
int run_tap(const double*P,int nx,int ny,const double*hs,int nxs,int nys,
            double*z_tr,double*z_rt,double*a_tr,double*a_rt,double*p_tr,double*p_rt,double*f_tr,double*f_rt,double*stats){
  double L=P[0],vs=P[1],dt=P[2],m=P[3],k=P[4],om0=P[5],Q=P[6],om=P[7],Fd=P[8]; FP f; f.R=P[9];f.Es=P[10];f.H=P[11];f.a0=P[12];f.eta=P[13]; f.Fadh=f.H*f.R/(6*f.a0*f.a0); f.A43=4.0/3.0*f.Es*sqrt(f.R);
  double Asp=P[14],Ki=P[15],Kp=P[16],wz=P[17],zeta=P[18],tau_d=P[19],tau_lp=P[20],nsx=P[21],vx=P[22],vy=P[23],vz=P[24],tau_th=P[25],t0=P[26],pad=P[27],ds=P[28]; uint64_t seed=(uint64_t)P[29]; double line_skip=P[30],gap0=P[31],pre_max=P[32],Afree=P[33];
  seed_rng(seed);
  double T=2*M_PI/om; int nst=(int)ceil(T/dt); double h=T/nst; double c=m*om0/Q;
  double pw=L/nx; double Tpix=pw/vs; double alpha=h/tau_lp; if(alpha>1)alpha=1;
  int nd=(int)lround(tau_d/h); if(nd<0)nd=0; int nb=nd+1; double*buf=(double*)malloc(sizeof(double)*nb);
  // free steady state at drive om
  double r=om/om0; double Af=Fd/k/sqrt((1-r*r)*(1-r*r)+(r/Q)*(r/Q)); double phif=atan2(r/Q,1-r*r);
  double fmax=-1e300; double tline0=0; double t=0; int nfail=0;
  double nsx_eff=nsx*sqrt(1.0/h);   /* detector noise: nsx is the rms in a 500 kHz band (white, 1 us sampling); scaled so the lock-in noise does not depend on the time step */
  double x=0,v=0,I=0,Qs=0,z=0,zv=0,integ=0; int bi=0;
  for(int j=0;j<ny;j++){
    double y=(j+0.5)*L/ny;
    // ---- engage: tip stationary at x=0.5 pw, free oscillation, feedback on, until amplitude settles at setpoint
    double kd0=(tau_th>0)?(tau_th*exp(-t0/tau_th)*(1-exp(-tline0/tau_th))):tline0;
    double sf=interp2(hs,nxs,nys,ds,pad,0.5*pw+vx*kd0,y+vy*kd0)+vz*kd0;
    z=sf+Afree+gap0; zv=0; integ=z; for(int i=0;i<nb;i++)buf[i]=z; bi=0;
    x=Af*cos(om*t-phif); v=-Af*om*sin(om*t-phif); I=Af*cos(phif); Qs=Af*sin(phif);
    double tp=0; int stable=0; int engaged=0;
    while(tp<pre_max){
      for(int s=0;s<nst;s++){
        rk4step_ev(&f,&x,&v,t,h,z-sf,k,c,m,Fd,om,NULL,0); t+=h; tp+=h;
        I+=((2*x*cos(om*t))-I)*alpha; Qs+=((2*x*sin(om*t))-Qs)*alpha;
        double Am=sqrt(I*I+Qs*Qs); double e=Asp-Am; integ+=Ki*e*h; double u=Kp*e+integ;
        buf[bi]=u; bi++; if(bi>=nb)bi=0; double ud=buf[bi];   /* delay = nd steps exactly (nd=0: no delay) */
        if(wz*h>0.3){ zv=(ud-z)/h; z=ud; } else { double za=wz*wz*(ud-z)-2*zeta*wz*zv; zv+=za*h; z+=zv*h; }
      }
      double Am=sqrt(I*I+Qs*Qs);
      if(fabs(Am-Asp)<0.03*Asp && tp>2000.0) stable++; else stable=0;
      if(stable>=(int)(1500.0/T)){ engaged=1; break; }
    }
    if(!engaged) nfail++;
    // ---- scan trace then retrace
    double tl=tline0;
    for(int dir=0;dir<2;dir++){
      for(int ip=0;ip<nx;ip++){
        int ix=(dir==0)?ip:(nx-1-ip); double xa=ix*pw,xb=(ix+1)*pw;
        long nsub=(long)ceil(Tpix/h); double fpk=-1e300; double zrec=0,arec=0,prec=0; double sI=0,sQ=0;
        for(long s=0;s<nsub;s++){
          double fr=(s+0.5)/nsub; double xp=(dir==0)?(xa+fr*pw):(xb-fr*pw);
          double tt=tl+(ip+fr)*Tpix;
          double kdec=(tau_th>0)?(tau_th*exp(-t0/tau_th)*(1-exp(-tt/tau_th))):tt;
          double surf=interp2(hs,nxs,nys,ds,pad,xp+vx*kdec,y+vy*kdec)+vz*kdec;
          double F=fts(&f,z+x-surf,v); rk4step_ev(&f,&x,&v,t,h,z-surf,k,c,m,Fd,om,NULL,0); t+=h;
          double xm=x+nsx_eff*rgauss();
          I+=((2*xm*cos(om*t))-I)*alpha; Qs+=((2*xm*sin(om*t))-Qs)*alpha;
          double Am=sqrt(I*I+Qs*Qs); double e=Asp-Am; integ+=Ki*e*h; double u=Kp*e+integ;
          buf[bi]=u; bi++; if(bi>=nb)bi=0; double ud=buf[bi];   /* delay = nd steps exactly (nd=0: no delay) */
          if(wz*h>0.3){ zv=(ud-z)/h; z=ud; } else { double za=wz*wz*(ud-z)-2*zeta*wz*zv; zv+=za*h; z+=zv*h; }
          if(F>fpk)fpk=F; if(F>fmax)fmax=F; sI+=I; sQ+=Qs;
          if(s==nsub/2){ zrec=z; }
        }
        { double mI=sI/nsub, mQ=sQ/nsub; arec=sqrt(mI*mI+mQ*mQ); prec=atan2(mQ,mI); }
        size_t id=(size_t)j*nx+ix;
        if(dir==0){ z_tr[id]=zrec; a_tr[id]=arec; p_tr[id]=prec; f_tr[id]=fpk; } else { z_rt[id]=zrec; a_rt[id]=arec; p_rt[id]=prec; f_rt[id]=fpk; }
      }
      tl+=nx*Tpix;
    }
    tline0+=line_skip;
  }
  stats[0]=fmax; stats[1]=nfail; free(buf); return 0;
}
