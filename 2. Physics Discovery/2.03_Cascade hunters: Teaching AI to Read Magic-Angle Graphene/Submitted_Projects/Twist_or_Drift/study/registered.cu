// Direct pair registration. The only arrays supplied are inner products of observed spectra,
// inner products between neighboring samples of a survey, and the two coordinate grids.
// No simulated or fitted library parameters are used.
extern "C" __global__ void registered(
        const float * const __restrict__ R, // batch x nt x ng x ne
        const float * const __restrict__ G, // batch x ng x ne x 4, local gram entries
        const int * const __restrict__ g0, const float * const __restrict__ gv,
        const int * const __restrict__ e0, const float * const __restrict__ ev,
        const int nt, const int ng, const int ne, const int nd, const int ns,
        float * const __restrict__ out) {
    int b=blockIdx.z, j=blockIdx.y;
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=ns)return;
    float sum=0.f;
    for (int c=0;c<nt;c++) {
        const int q=g0[j*nt+c]*ne+e0[c*ns+k];
        const float w=gv[j*nt+c],s=ev[c*ns+k];
        const float u=1.f-w,t=1.f-s;
        const int addr=(b*nt+c)*ng*ne+q;
        const float aa=R[addr]*t+R[addr+1]*s;
        const float bb=R[addr+ne]*t+R[addr+ne+1]*s;
        const float cross=fmaxf(0.f,u*aa+w*bb);
        const int off=(b*ng*ne+q)*4;
        // g00=(0,0), g01=(0,1), g10=(1,0), g11=(1,1) in gate,energy.
        const float xy=t*t*G[off+1]+t*s*(G[off+2]+G[off+3])+s*s*G[off+5];
        const float norm0=1.f+2.f*t*s*(G[off]-1.f);
        const float norm1=1.f+2.f*t*s*(G[off+ne*4]-1.f);
        const float norm2=u*u*norm0+w*w*norm1+2.f*u*w*xy;
        sum+=fmaxf(0.f,1.f-cross*cross/fmaxf(1.e-10f,norm2));
    }
    out[(b*nd+j)*ns+k]=sum/nt;
}
