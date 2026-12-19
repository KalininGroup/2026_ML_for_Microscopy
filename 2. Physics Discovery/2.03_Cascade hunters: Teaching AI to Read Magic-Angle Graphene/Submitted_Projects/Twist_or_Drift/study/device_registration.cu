// One block for a candidate translation and slope at a single bias shift.
// Gate interpolation is linear on the UNNORMALIZED projected columns.
extern "C" __global__ void loss(
 const double* __restrict__ R, const double* __restrict__ N,
 const double* __restrict__ P, const int* __restrict__ J,
 const double* __restrict__ W, double* __restrict__ Z,
 int nc, int na, int nj) {
    const int d=blockIdx.x, row=blockIdx.y;
    double sum=0.;
    const int t=threadIdx.x;
    for(int col=t;col<nc;col+=blockDim.x){
        int l=J[d*nc+col], h=l+1;
        double b=W[d*nc+col],a=1.-b;
        double norm=a*a*N[row*na+l]+b*b*N[row*na+h]+2.*a*b*P[row*(na-1)+l];
        int offset=(row*nc+col)*na;
        double dot=fmax(0.,a*R[offset+l]+b*R[offset+h]);
        sum+=dot*dot/fmax(norm,1e-60);
    }
    for(int i=16;i>0;i>>=1)sum+=__shfl_down_sync(0xffffffff,sum,i);
    __shared__ double lane[4];
    if((t&31)==0)lane[t>>5]=sum;
    __syncthreads();
    if(t==0)Z[row*nj+d]=1.-(lane[0]+lane[1]+lane[2]+lane[3])/nc;
}
