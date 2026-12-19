// Every thread visits one gate calibration and one energy-shift pair.
// Masks are bytes, one bit per training fold. Only training data enter each sum.
extern "C" __global__ void fit(const double* __restrict__ dots,const int* __restrict__ id,
                             const unsigned char* __restrict__ train, double* __restrict__ score,
                             int nc,int nr,int ng,int ns,int nw){
    const int b=blockIdx.z,g=blockIdx.y,s=blockIdx.x*blockDim.x+threadIdx.x;
    if(s>=ns)return;
    double v[8]={};
    for(int col=0;col<nc;col++){
        int r=id[g*nc+col];
        double d=fmax(0.,dots[((b*nc+col)*nr+r)*ns+s]);
        double z=fma(-d,d,1.);
        unsigned char use=train[col];
        #pragma unroll
        for(int k=0;k<8;k++) v[k]+=(use&(1<<k))?z:0.;
    }
    for(int k=0;k<nw;k++)score[((b*nw+k)*ng+g)*ns+s]=v[k];
}
