// Contact-mode AFM twin kernel (SIMULATED). Units: nm, s, nN (k in nN/nm), Hertz contact tabulated outside.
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
  int i=(int)gx, j=(int)gy; double fx=gx-i, fy=gy-j;
  const double*p=h+(size_t)j*nx+i;
  return (1-fy)*((1-fx)*p[0]+fx*p[1])+fy*((1-fx)*p[nx]+fx*p[nx+1]);
}
static inline double tab(const double*t,int nt,double c0,double dc,double c){
  if(c<=c0) return 0.0;
  double g=(c-c0)/dc; int i=(int)g; if(i>=nt-1){ return t[nt-1]+(t[nt-1]-t[nt-2])/dc*(c-(c0+(nt-1)*dc)); }
  double f=g-i; return t[i]*(1-f)+t[i+1]*f;
}

// grey dilation of h (nx*ny) by a sphere(R)+cone tip; out = apex height envelope
void dilate(const double*h,int nx,int ny,double ds,double R,double*out){
  double hmin=1e300,hmax=-1e300; for(size_t i=0;i<(size_t)nx*ny;i++){ if(h[i]<hmin)hmin=h[i]; if(h[i]>hmax)hmax=h[i]; }
  double H=hmax-hmin; double ucut=0.94*R; double dcut=R*(1-cos(1.2217304763960306)); double sl=tan(1.2217304763960306);
  // radius at which depth == H (+ margin)
  double rmax;
  { double ru=sqrt(R*R-(R-fmin(H,dcut))*(R-fmin(H,dcut))); rmax=ru; if(H>dcut) rmax=ucut+(H-dcut)/sl; }
  int w=(int)ceil(rmax/ds)+1;
  int nk=2*w+1; double*kd=(double*)malloc(sizeof(double)*nk*nk);
  for(int a=-w;a<=w;a++)for(int b=-w;b<=w;b++){ double u=sqrt((double)(a*a+b*b))*ds; double d;
    if(u<=ucut) d=R-sqrt(R*R-u*u); else d=dcut+(u-ucut)*sl; kd[(a+w)*nk+(b+w)]=d; }
  for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){ double best=-1e300;
    for(int a=-w;a<=w;a++){int jj=j+a; if(jj<0)jj=0; if(jj>=ny)jj=ny-1;
      for(int b=-w;b<=w;b++){int ii=i+b; if(ii<0)ii=0; if(ii>=nx)ii=nx-1; double v=h[(size_t)jj*nx+ii]-kd[(a+w)*nk+(b+w)]; if(v>best)best=v;}}
    out[(size_t)j*nx+i]=best; }
  free(kd);
}

// params array P (doubles):
// 0 L  1 v  2 dt  3 tau_c  4 d_sp  5 Ki  6 Kp  7 wz  8 zeta  9 tau_d  10 noise_d  11 noise_z  12 tau_n(noise corr time)
// 13 vx 14 vy 15 vz (nm/s)  16 tau_th (s)  17 t0 (s)  18 pad  19 ds  20 c0  21 dc  22 kspring  23 seed  24 line_dt_skip(time between simulated lines, s)
// 25 z_sat (nm) (0=off)
// ints: nx ny nxs nys nt
// out: z_tr,z_rt,e_tr,e_rt,f_tr,f_rt each ny*nx ; stats[0]=global max force ; stats[1]=final integ check
int run_frame(const double*P,int nx,int ny,const double*hs,int nxs,int nys,const double*dtab,int nt,
              double*z_tr,double*z_rt,double*e_tr,double*e_rt,double*f_tr,double*f_rt,double*stats){
  double L=P[0],v=P[1],dt=P[2],tau_c=P[3],d_sp=P[4],Ki=P[5],Kp=P[6],wz=P[7],zeta=P[8],tau_d=P[9];
  double sd=P[10],sz=P[11],tn=P[12],vx=P[13],vy=P[14],vz=P[15],tau_th=P[16],t0=P[17],pad=P[18],ds=P[19],c0=P[20],dc=P[21],ks=P[22];
  uint64_t seed=(uint64_t)P[23]; double line_skip=P[24];
  seed_rng(seed);
  double pw=L/nx; double Tpix=pw/v; int nsub=(int)ceil(Tpix/dt); if(nsub<2)nsub=2; double h=Tpix/nsub;
  double alpha=1-exp(-h/tau_c); double an=exp(-h/tn); double bn=sqrt(1-an*an);
  int nd=(int)lround(tau_d/h); if(nd<0)nd=0; int nb=nd+1; double*buf=(double*)malloc(sizeof(double)*nb);
  // initial condition: find c_sp with d_eq(c)=d_sp by bisection
  double lo=c0,hi=c0+(nt-1)*dc; for(int it=0;it<80;it++){double m=0.5*(lo+hi); if(tab(dtab,nt,c0,dc,m)<d_sp)lo=m;else hi=m;} double csp=0.5*(lo+hi);
  double ypos0=0.0;
  double dr0=0; // drift at t=0 is zero by construction
  double z=interp2(hs,nxs,nys,ds,pad,0.5*pw,ypos0)-csp; double zv=0, integ=z, d=d_sp, nzn=0, nzz=0; for(int i=0;i<nb;i++)buf[i]=z; int bi=0;
  double fmax=-1e300; double tline0=0;
  double sat=P[25];
  for(int j=0;j<ny;j++){
    double y=(j+0.5)*L/ny; 
    { // new simulated line: start from tracking equilibrium (lines between simulated ones are skipped)
      double tl0=tline0; double kd0=(tau_th>0)?(tau_th*exp(-t0/tau_th)*(1-exp(-tl0/tau_th))):tl0;
      double sf=interp2(hs,nxs,nys,ds,pad,0.5*pw+vx*kd0,y+vy*kd0)+vz*kd0; z=sf-csp; zv=0; integ=z; d=d_sp; for(int i=0;i<nb;i++)buf[i]=z; bi=0; }
    for(int dir=0;dir<2;dir++){
      double tl=tline0+dir*(L/v);
      for(int ip=0;ip<nx;ip++){
        int ix=(dir==0)?ip:(nx-1-ip);
        double xa=(ix)*pw, xb=(ix+1)*pw; // pixel spans xa..xb
        double fpk=-1e300; double zrec=0,erec=0;
        for(int s=0;s<nsub;s++){
          double fr=(s+0.5)/nsub; double x=(dir==0)?(xa+fr*pw):(xb-fr*pw);
          double t=tl+(ip+fr)*Tpix; // time within scan since frame start
          double tt=t+t0; double ex; 
          double kdec=(tau_th>0)?(tau_th*exp(-t0/tau_th)*(1-exp(-t/tau_th))):t;
          double Dx=vx*kdec,Dy=vy*kdec,Dz=vz*kdec; (void)ex; (void)tt;
          double surf=interp2(hs,nxs,nys,ds,pad,x+Dx,y+Dy)+Dz;
          double c=surf-z;
          double de=tab(dtab,nt,c0,dc,c);
          d+=(de-d)*alpha;
          nzn=nzn*an+bn*rgauss();
          double meas=d+sd*nzn;
          double e=meas-d_sp;
          integ+=Ki*e*h;
          double u=Kp*e+integ;
          if(sat>0){ if(u>z+sat)u=z+sat; if(u<z-sat)u=z-sat; }
          buf[bi]=u; bi++; if(bi>=nb)bi=0; double ud=buf[bi];   /* delay = nd steps exactly (nd=0: no delay) */
          if(wz*h>0.3){ zv=(ud-z)/h; z=ud; } else { double za=wz*wz*(ud-z)-2*zeta*wz*zv; zv+=za*h; z+=zv*h; }
          double F=ks*d; if(F>fpk)fpk=F; if(F>fmax)fmax=F;
          if(s==nsub/2){ zrec=z; erec=e; }
        }
        double zo=zrec+sz*rgauss();
        if(dir==0){ z_tr[(size_t)j*nx+ix]=zo; e_tr[(size_t)j*nx+ix]=erec; f_tr[(size_t)j*nx+ix]=fpk; }
        else { z_rt[(size_t)j*nx+ix]=zo; e_rt[(size_t)j*nx+ix]=erec; f_rt[(size_t)j*nx+ix]=fpk; }
      }
    }
    tline0+=line_skip;
  }
  stats[0]=fmax; stats[1]=z;
  free(buf); return 0;
}
