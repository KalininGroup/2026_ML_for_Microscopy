// Apply the 7 point quadrature on the native filling grid, after convolution
// in energy. At a fixed gate, the evaluation energy is shared across nodes.
extern "C" __global__ void projected_spectrum(
  const double* __restrict__ L,const int* __restrict__ row,
  const double* __restrict__ frac,const double* __restrict__ qweight,
  const double* __restrict__ bias,const double* __restrict__ shift,
  double* __restrict__ out,int ncol,int nv,int nw,int nr,
  double w0,double dw,int linear){
 int e=blockIdx.x*blockDim.x+threadIdx.x;
 if(e>=nv)return;
 int h=blockIdx.z,c=blockIdx.y,g=h*ncol+c;
 double at=fmax(0.,fmin((double)(nw-1),(bias[e]-shift[g]-w0)/dw));
 int lo=min((int)at,nw-2);
 double part=at-lo,total=0.;
 for(int i=0;i<7;i++){
   int j=7*g+i;
   const double *y=L+(h*nr+row[j])*nw+lo;
   double v=y[0]+part*(y[1]-y[0]);
   if(linear){
     double high=y[nw]+part*(y[nw+1]-y[nw]);
     v+=frac[j]*(high-v);
   }
   total+=qweight[i]*v;
 }
 out[g*nv+e]=total;
}
