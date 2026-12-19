// Each observation column has at most one class of removable pixels.
// The number of rows and gates can vary by spectral library element.
extern "C" __global__ void stripe(const double *full,const double *rest,
     const int *index,const int *type,int nc,int nr,int ns,int N,double *out) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=N)return;
    const int g=t/ns, s=t%ns;
    double z[4]={0.,0.,0.,0.};
    for(int j=0;j<nc;j++){
        int i=(j*nr+index[g*nc+j])*ns+s;
        const double a=full[i];
        if(!type[j]){z[0]+=a;continue;}
        double b=rest[i];
        z[0]+=b;z[type[j]]+=a-b;
    }
    #pragma unroll
    for(int k=0;k<8;k++)out[k*N+t]=(z[0]+((k&1)?z[1]:0.)+
                                     ((k&2)?z[2]:0.)+((k&4)?z[3]:0.))/nc;
}
