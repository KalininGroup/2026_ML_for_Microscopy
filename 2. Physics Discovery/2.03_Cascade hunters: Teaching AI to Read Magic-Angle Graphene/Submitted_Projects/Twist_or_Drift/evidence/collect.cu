// X, Y, Z are disjoint central, disjoint outer and full photometric fits.
// Keep separate sums for near-integer and interior columns in each split.
// Memory is column x filling x shift and adjacent threads vary shift first.
extern "C" __global__ void sum6(const double *X,const double *Y,const double *Z,
           const int *index,const int *part,const int nc,const int nr,const int ns,
           const int n, double *out) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n)return;
    const int g=t/ns, s=t%ns;
    double z[18];
    #pragma unroll
    for(int k=0;k<18;k++)z[k]=0.;
    for(int j=0;j<nc;j++){
        int i=(j*nr+index[g*nc+j])*ns+s;
        int b=part[j]%2*3;
        int fold=part[j]/2;
        double a=X[i],c=Y[i],d=Z[i];
        z[b]+=a;z[b+1]+=c;z[b+2]+=d;
        if(fold>0){
            int k=b+6*fold;
            z[k]+=a;z[k+1]+=c;z[k+2]+=d;
        }
    }
    #pragma unroll
    for(int k=0;k<18;k++)out[k*n+t]=z[k];
}
