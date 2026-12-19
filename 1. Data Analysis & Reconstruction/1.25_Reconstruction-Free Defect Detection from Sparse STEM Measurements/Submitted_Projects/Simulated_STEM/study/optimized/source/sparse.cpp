// Physical sparse STEM scoring. Single lane, fixed dimensions, finite inputs validated in backend.py.
// Retains the cell unfold, five-row completion and weighted readout of the original internal
// C++ source. This version adds compact observed-coordinate scoring and fuses dense moments.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cfenv>
#include <limits>
using D=double;
using I=std::int32_t;
using U=std::uint8_t;
using T=std::uint16_t;
using Q=std::int64_t;
constexpr int W=1024, L=W*W, B=80*80, M=209715;
static_assert(sizeof(float)==4 && sizeof(D)==8 && std::numeric_limits<D>::is_iec559);
struct Basis {
    const D *f,*off,*drift;
    const I *sites;
    // Round lattice coordinates to nearest-even before folding on both parity groups.
    bool project(int x, int y, T& code, I& id) const noexcept {
        const D dx=x+.5-drift[y]-off[0], dy=y+.5-off[1];
        const D u=dx*f[0]+dy*f[1], v=dx*f[2]+dy*f[3];
        const D a=std::nearbyint(u), b=std::nearbyint(v);
        if (!(a>=-128 && a<128 && b>=-128 && b<128))return false;
        const int i=int(a),j=int(b);
        const int p=int((u-a+.5)*80)%80;
        const int q=int((v-b+.5)*80)%80;
        code=T(80*p+q+B*((i+j+256)%2));
        id=sites[(i+128)*256+j+128];
        return true;
    }
};
inline void sample(D *moments,int index,D v) noexcept {
    moments[index]+=1.;moments[2*B+index]+=v;moments[4*B+index]+=v*v;
}
inline int other(int code) noexcept {return code>=B ? code-B : code+B;}
struct Posterior {
    int n;
    const D *xy,*profile,*var;
    D baseline;
    D* out;
    bool accumulate(int id,int ref,int x,int y,D innovation) const noexcept {
        if (id<0)return true;
        if (id>=n)return false;
        D dx=x+.5-xy[2*id],dy=y+.5-xy[2*id+1],r2=dx*dx+dy*dy;
        if (r2<=30.25) {
            D h=std::max(profile[ref]-baseline,0.)*std::exp(-r2/48.);
            D w=1./var[ref];
            out[2*id]+=h*w*innovation;
            out[2*id+1]+=w*h*h;
        }
        return true;
    }
};
extern "C" int sparse_geometry(const Q*x,const Q*y,const D*z,const D*f,const D*offset,
        const D*drift,const I*sites,T*code,I*ids,D*moments) {
    if(std::fegetround()!=FE_TONEAREST)return 2;
    Basis g{f,offset,drift,sites};
    Q last=-1;
    for(int k=0;k<M;++k) {
        if(x[k]<0||x[k]>=W||y[k]<0||y[k]>=W||y[k]*W+x[k]<=last)return 1;
        last=y[k]*W+x[k];
        if(!g.project(int(x[k]),int(y[k]),code[k],ids[k]))return 1;
        sample(moments,code[k],z[k]);
    }
    return 0;
}
extern "C" int sparse_weighted(const Q*x,const Q*y,const D*z,const T*code,const I*ids,
        int n,const D*xy,const D*p,const D*v,D bg,D*out) {
    Posterior t{n,xy,p,v,bg,out};
    D residual[W];
    for(int start=0;start<M;) {
        int end=start;
        D bias[2]={},cnt[2]={};
        while(end<M && y[end]==y[start]) {
            if (end-start>=W||code[end]>=2*B)return 1;
            D r=p[other(code[end])]-z[end];
            residual[end-start]=r;
            int fold=code[end]/B;
            bias[fold]+=r;cnt[fold]++;
            ++end;
        }
        bias[0]/=std::max(1.,cnt[0]);bias[1]/=std::max(1.,cnt[1]);
        for(int k=start;k<end;++k) {
            D r=residual[k-start]-bias[1-code[k]/B];
            if(!t.accumulate(ids[k],other(code[k]),int(x[k]),int(y[k]),r))return 1;
        }
        start=end;
    }
    return 0;
}
extern "C" int dense_geometry(const float*z,const U*m,const D*f,const D*off,const D*drift,
        const I*sites,const D*mean,const D*sd,T*code,I*ids,D*cell) {
    if(std::fegetround()!=FE_TONEAREST)return 2;
    Basis g{f,off,drift,sites};
    for(int y=0,k=0;y<W;++y)for(int x=0;x<W;++x,++k) {
        if(!g.project(x,y,code[k],ids[k]))return 1;
        if(m[k]) {
            int pos=code[k]%B;
            cell[pos]+=1.;cell[B+pos]+=(z[k]-mean[y])/sd[y];
        }
    }
    return 0;
}
inline D h5(D a,D b,D c,D d,D e) noexcept {return c*.375+(a+e)*.0625+(b+d)*.25;}
extern "C" int complete(const float*z,const U*m,const T*code,const D*cell,const D*mean,const D*sd,
        float*img,D*moments) {
    D lines[2][5][W]={},obs[W+4]={},mask[W+4]={};
    for(int j=0;j<W+2;++j) {
        int r=j%5;
        if(j<W) {
            for(int x=0;x<W;++x) {
                int k=j*W+x;
                mask[x+2]=m[k];
                obs[x+2]=m[k]?(z[k]-mean[j])/sd[j]-cell[code[k]%B]:0.;
            }
            for(int x=0;x<W;++x) {
                lines[0][r][x]=h5(obs[x],obs[x+1],obs[x+2],obs[x+3],obs[x+4]);
                lines[1][r][x]=h5(mask[x],mask[x+1],mask[x+2],mask[x+3],mask[x+4]);
            }
        } else for(auto& line:lines)std::fill(line[r],line[r]+W,0.);
        if(j<2)continue;
        int y=j-2,i1=(r+1)%5,i2=(r+2)%5,i3=(r+3)%5,i4=(r+4)%5;
        for(int x=0;x<W;++x) {
            int k=y*W+x;
            if(m[k])img[k]=z[k];
            else {
                auto filter=[&](int b) {
                    auto p=lines[b];
                    return h5(p[i1][x],p[i2][x],p[i3][x],p[i4][x],p[r][x]);
                };
                D t=cell[code[k]%B]+filter(0)/(filter(1)+.015625);
                img[k]=float(t*sd[y]+mean[y]);
            }
            if(code[k]>=2*B)return 1;
            sample(moments,code[k],(img[k]-mean[y])/sd[y]);
        }
    }
    return 0;
}
extern "C" int dense_weighted(const float*z,const T*code,const I*ids,const D*mean,const D*sd,
        int n,const D*xy,const D*p,const D*v,D bg,D*out) {
    Posterior t{n,xy,p,v,bg,out};
    for(int y=0;y<W;++y) {
        D bias[2]={},cnt[2]={},resid[W];
        for(int x=0;x<W;++x) {
            int k=y*W+x;if(code[k]>=2*B)return 1;
            int f=code[k]/B;
            D r=p[other(code[k])]-(z[k]-mean[y])/sd[y];
            bias[f]+=r;cnt[f]++;resid[x]=r;
        }
        bias[0]/=std::max(cnt[0],1.);bias[1]/=std::max(cnt[1],1.);
        for(int x=0;x<W;++x) {
            int k=y*W+x;D r=resid[x]-bias[1-code[k]/B];
            if(!t.accumulate(ids[k],other(code[k]),x,y,r))return 1;
        }
    }
    return 0;
}
