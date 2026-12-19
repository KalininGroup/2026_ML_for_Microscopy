// LMF-only THF resolvent. Two independent 6 x 6 valleys, each a 2 + 2 + 2 star.
// Every thread handles one (momentum, valley, frequency) point in double precision.
// No fast-math. All reductions use a fixed tree, without floating-point atomics.
struct Z {
    double x,y;
    __device__ __forceinline__ Z(double a=0.,double b=0.):x(a),y(b) {}
};
__device__ __forceinline__ Z operator+(Z a,Z b){return Z(a.x+b.x,a.y+b.y);}
__device__ __forceinline__ Z operator-(Z a,Z b){return Z(a.x-b.x,a.y-b.y);}
__device__ __forceinline__ Z operator*(Z a,Z b){return Z(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
__device__ __forceinline__ Z operator*(Z a,double b){return Z(a.x*b,a.y*b);}
__device__ __forceinline__ Z operator*(double b,Z a){return a*b;}
__device__ __forceinline__ Z bar(Z a){return Z(a.x,-a.y);}
__device__ __forceinline__ double norm(Z z){return z.x*z.x+z.y*z.y;}
__device__ __forceinline__ Z inv(Z a){return bar(a)*(1./norm(a));}
__device__ __forceinline__ double sum32(double x){
    #pragma unroll
    for(int d=16;d;d/=2)x+=__shfl_down_sync(0xffffffffu,x,d);
    return x;
}
// z = inverse bare c propagator, r = bare f propagator.
// D = diag(d,d*), T = [[g,a],[a*,g]], B = (zI-M sigma_x)^(-1).
// U = (zI-D B D^H - T T r)^(-1).
struct Block {
    Z d,a,b,c,r,u,v,w;
    double g;
    __device__ __forceinline__ Block(const double* p, Z z, Z f){
        d=Z(p[0],p[1]);a=Z(p[2],p[3]);g=p[4];
        double m=p[5];
        Z h=inv(z*z-Z(m*m));
        b=z*h;c=m*h;r=inv(f);
        Z x=z-b*norm(d)-r*(g*g+norm(a));
        Z y=d*d*c+a*(2.*g)*r;
        Z t=bar(d*d)*c+bar(a)*(2.*g)*r;
        Z detinv=inv(x*x-y*t);
        u=x*detinv; v=y*detinv; w=t*detinv;
    }
    __device__ __forceinline__ Z trace() const {
        Z d2=d*d;
        Z fb=Z(2.*g)*a;
        Z ff=2.*r+r*r*(2.*(g*g+norm(a))*u+fb*w+bar(fb)*v);
        Z bb=2.*b+2.*norm(d)*(b*b+c*c)*u+2.*b*c*(d2*w+bar(d2)*v);
        return (2.*u+bb)+ff;
    }
};
extern "C" __global__ void filling(const double* __restrict__ p,const double* __restrict__ wk,
                           const double* __restrict__ energy,const Z* __restrict__ sigma,
                           const double* __restrict__ fdw,int nw,double ec,double ef,double gc,
                           double* __restrict__ partial) {
    int k=blockIdx.y,t=blockIdx.x*blockDim.x+threadIdx.x;
    double y=0.;
    if(t<nw){
        double e=energy[t];
        Block B(p+k*6,Z(e+ec,gc),Z(e+ef)-sigma[t]);
        y=B.trace().y*fdw[t]*wk[k];
    }
    double v=sum32(y);
    if((threadIdx.x&31)==0)partial[k*(gridDim.x*blockDim.x/32)+t/32]=v;
}

__device__ __forceinline__ void emit(Z value, int i,int j,double weight,double fw,
                                      Z* __restrict__ dm,Z* __restrict__ diag,int nw,int k,int t){
    if(i==j && t<nw)diag[(k*6+i)*nw+t]=weight*value;
    double re=sum32(value.x*fw),im=sum32(value.y*fw);
    if((threadIdx.x&31)==0)dm[((k*(gridDim.x*blockDim.x/32)+t/32)*36)+i*6+j]=Z(re,im);
}
extern "C" __global__ void local_matrices(const double* __restrict__ p,const double* __restrict__ wk,
                          const double* __restrict__ energy,const Z* __restrict__ sigma,
                          const double* __restrict__ fdw,int nw,double ec,double ef,double gc,
                          Z* __restrict__ dm,Z* __restrict__ diag) {
    int k=blockIdx.y,t=blockIdx.x*blockDim.x+threadIdx.x,jj=t<nw?t:0;
    double e=energy[jj];
    Block B(p+k*6,Z(e+ec,gc),Z(e+ef)-sigma[jj]);
    double wt=wk[k],fw=(t<nw?fdw[t]*wt:0.);
    Z U[2][2]={{B.u,B.v},{B.w,B.u}};
    Z L[4][2]={{B.b*bar(B.d),B.c*B.d},{B.c*bar(B.d),B.b*B.d},
               {B.r*B.g,B.r*B.a},{B.r*bar(B.a),B.r*B.g}};
    Z R[2][4]={{B.d*B.b,B.d*B.c,B.g*B.r,B.a*B.r},
               {bar(B.d)*B.c,bar(B.d)*B.b,bar(B.a)*B.r,B.g*B.r}};
    Z UR[2][4];
    #pragma unroll
    for(int i=0;i<2;++i){
        #pragma unroll
        for(int j=0;j<2;++j)emit(U[i][j],i,j,wt,fw,dm,diag,nw,k,t);
        #pragma unroll
        for(int j=0;j<4;++j){
            UR[i][j]=U[i][0]*R[0][j]+U[i][1]*R[1][j];
            emit(UR[i][j],i,j+2,wt,fw,dm,diag,nw,k,t);
        }
    }
    #pragma unroll
    for(int i=0;i<4;++i){
        #pragma unroll
        for(int j=0;j<2;++j)emit(L[i][0]*U[0][j]+L[i][1]*U[1][j],i+2,j,wt,fw,dm,diag,nw,k,t);
        #pragma unroll
        for(int j=0;j<4;++j){
            Z base=(i<2 && j<2)?((i==j)?B.b:B.c):((i==j)?B.r:Z());
            Z G=base+L[i][0]*UR[0][j]+L[i][1]*UR[1][j];
            emit(G,i+2,j+2,wt,fw,dm,diag,nw,k,t);
        }
    }
}
