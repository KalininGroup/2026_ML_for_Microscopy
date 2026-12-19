// Input correlations [observation, column, theory filling, bias shift].
// Threads share one gate mapping and visit the 65 data columns in order.
// Output all 49 consecutive 17-column windows and the full-gate mean.
extern "C" __global__ void sliding(const double *R,const int *idx,double *Y,
                                   int ncol,int nrow,int ng,int ns,int win) {
    const int g=blockIdx.x,b=blockIdx.y,s=threadIdx.x;
    if(s>=ns)return;
    const int nw=ncol-win+1;
    double sum=0.,full=0.;
    const int stride=nrow*ns;
    const double *base=R+b*ncol*stride+s;
    const int *j=idx+g*ncol;
    for(int col=0;col<ncol;col++){
        const double a=fmax(0.,base[col*stride+j[col]*ns]);
        const double cost=1.-a*a;
        sum+=cost;
        full+=cost;
        if(col>=win){
            const int z=col-win;
            const double c=fmax(0.,base[z*stride+j[z]*ns]);
            sum-=(1.-c*c);
        }
        if(col+1>=win) Y[((b*(nw+1)+col+1-win)*ng+g)*ns+s]=sum/win;
    }
    Y[((b*(nw+1)+nw)*ng+g)*ns+s]=full/ncol;
}
