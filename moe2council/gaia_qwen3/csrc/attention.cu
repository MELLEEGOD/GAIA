#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdlib>
#include "decode.h"

namespace {
// Each partition consumes K and V once for all four heads in a GQA group.
// Partial numerators, maxima and denominators never leave FP32 scratch.
constexpr int Stride=D+4;

// Read once when the extension loads, outside graph capture.
const bool reuse_pages=[] {
    const char* flag=std::getenv("GAIA_PAGED_M4_REUSE");
    return !flag || flag[0]!='0' || flag[1]!='\0';
}();

__device__ __forceinline__ float max32(float x) {
    #pragma unroll
    for (int d=16; d; d/=2) x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,d));
    return x;
}

__device__ __forceinline__ float sum32(float x) {
    #pragma unroll
    for (int d=16; d; d/=2) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}

template<bool Paged>
__device__ void select(Bank b,const int64_t* pos,int m,int head,int index,
                       const half*& k,const half*& v,float& bias) {
    bias=0;
    int p=int(pos[m]);
    if (unsigned(p)>=b.capacity) return;
    if (!Paged) {
        if (index<=p) {
            k=b.key+(index*8+head)*D;
            v=b.value+(index*8+head)*D;
        }
        return;
    }
    const half* bank;
    int n;
    if (index<b.local_size) {
        if (index>=pos[0]) return;
        for (int j=0;j<=m;j++)
            if (unsigned(pos[j])>=b.capacity || index==b.slots[pos[j]]) return;
        bank=b.local;
        n=b.local_size;
    } else if ((index-=b.local_size)<b.spot_size) {
        if (index>=*b.published) return;
        bank=b.spot;
        n=b.spot_size;
    } else if ((index-=b.spot_size)<4) {
        if (index>m) return;
        k=b.key+(head*4+index)*D;
        v=b.value+(head*4+index)*D;
        return;
    } else {
        index-=4;
        if (index>=b.tail_size) return;
        bias=__half2float(__float2half_rn(b.bias[head*b.tail_size+index]));
        if (!isfinite(bias)) return;
        bank=b.tail;
        n=b.tail_size;
    }
    k=bank+(head*n+index)*D;
    v=k+8*n*D;
}

template<bool Paged>
__global__ void partition(const half* q,float* partial,const int64_t* pos,Bank b) {
    int t=threadIdx.x, lane=t%32, group=t/32, head=blockIdx.y, m=blockIdx.z;
    int start=blockIdx.x*Tile;
    int base=m*32+head*4;
    if (!Paged && start>pos[m]) return;
    __shared__ float logits[4][Tile];
    __shared__ const half* values[Tile];
    int col=t%16*8;
    const half* query=q+base*D+col;
    #pragma unroll 1
    for (int j=t/16;j<Tile;j+=8) {
        const half *key=nullptr, *value=nullptr;
        float bias;
        select<Paged>(b,pos,m,head,start+j,key,value,bias);
        if (!(t%16)) values[j]=value;
        uint4 kv=key ? *reinterpret_cast<const uint4*>(key+col) : make_uint4(0,0,0,0);
        #pragma unroll
        for (int h=0;h<4;h++) {
            uint4 qv=*reinterpret_cast<const uint4*>(query+h*D);
            float dot=0;
            #pragma unroll
            for (int i=0;i<4;i++) {
                float2 a=__half22float2(reinterpret_cast<half2*>(&qv)[i]);
                float2 k=__half22float2(reinterpret_cast<half2*>(&kv)[i]);
                dot+=a.x*k.x+a.y*k.y;
            }
            #pragma unroll
            for (int d=8;d;d/=2) dot+=__shfl_down_sync(0xffffffff,dot,d,16);
            if (!(t%16)) logits[h][j]=key ? dot*.08838834764831845f+bias : -CUDART_INF_F;
        }
    }
    __syncthreads();
    float a=logits[group][lane], c=logits[group][lane+32];
    float peak=max32(fmaxf(a,c));
    float mx=isfinite(peak) ? peak : 0;
    a=__expf(a-mx); c=__expf(c-mx);
    logits[group][lane]=a;
    logits[group][lane+32]=c;
    float den=sum32(a+c);
    auto dst=partial+((base+group)*gridDim.x+blockIdx.x)*Stride;
    if (!lane) { dst[D]=peak; dst[D+1]=den; }
    __syncthreads();
    float acc[4]={};
    #pragma unroll 8
    for (int i=0;i<Tile;i++) {
        float v=values[i] ? __half2float(values[i][t]) : 0;
        #pragma unroll
        for (int h=0;h<4;h++) acc[h]+=v*logits[h][i];
    }
    #pragma unroll
    for (int h=0;h<4;h++)
        partial[((base+h)*gridDim.x+blockIdx.x)*Stride+t]=acc[h];
}

// One block owns a KV tile for the whole verify window. The existing merge
// combines these per-row FP32 softmax states across tiles.
template<int M>
__global__ void verify_tile(const half* q,float* partial,const int64_t* pos,Bank b) {
    int t=threadIdx.x, lane=t%32, group=t/32, head=blockIdx.y;
    int start=blockIdx.x*Tile, col=t%16*8;
    __shared__ float logits[M*4][Tile];
    __shared__ const half* values[Tile];
    #pragma unroll 1
    for (int j=t/16;j<Tile;j+=8) {
        int index=start+j, staged=index-b.local_size-b.spot_size;
        const half *key=nullptr, *value=nullptr;
        float bias;
        // The first row sees the largest local ring, the last sees all staged KV.
        select<true>(b,pos,unsigned(staged)<4 ? M-1 : 0,head,index,key,value,bias);
        if (!(t%16)) values[j]=value;
        uint4 kv=key ? *reinterpret_cast<const uint4*>(key+col) : make_uint4(0,0,0,0);
        bool live=key!=nullptr;
        #pragma unroll
        for (int m=0;m<M;m++) {
            if (unsigned(pos[m])>=b.capacity ||
                (m && index<b.local_size && index==b.slots[pos[m]])) live=false;
            bool visible=live && !(unsigned(staged)<4 && staged>m);
            #pragma unroll
            for (int h=0;h<4;h++) {
                uint4 qv=*reinterpret_cast<const uint4*>(q+((m*8+head)*4+h)*D+col);
                float dot=0;
                #pragma unroll
                for (int i=0;i<4;i++) {
                    float2 a=__half22float2(reinterpret_cast<half2*>(&qv)[i]);
                    float2 k=__half22float2(reinterpret_cast<half2*>(&kv)[i]);
                    dot+=a.x*k.x+a.y*k.y;
                }
                #pragma unroll
                for (int d=8;d;d/=2) dot+=__shfl_down_sync(0xffffffff,dot,d,16);
                if (!(t%16)) logits[m*4+h][j]=visible ? dot*.08838834764831845f+bias : -CUDART_INF_F;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int m=0;m<M;m++) {
        auto row=logits[m*4+group];
        float a=row[lane], c=row[lane+32];
        float peak=max32(fmaxf(a,c));
        float mx=isfinite(peak) ? peak : 0;
        a=__expf(a-mx); c=__expf(c-mx);
        row[lane]=a; row[lane+32]=c;
        float den=sum32(a+c);
        auto dst=partial+(((m*8+head)*4+group)*gridDim.x+blockIdx.x)*Stride;
        if (!lane) { dst[D]=peak; dst[D+1]=den; }
    }
    __syncthreads();
    float acc[M*4]={};
    #pragma unroll 4
    for (int i=0;i<Tile;i++) {
        float v=values[i] ? __half2float(values[i][t]) : 0;
        #pragma unroll
        for (int r=0;r<M*4;r++) acc[r]+=v*logits[r][i];
    }
    #pragma unroll
    for (int r=0;r<M*4;r++)
        partial[(((r/4*8+head)*4+r%4)*gridDim.x+blockIdx.x)*Stride+t]=acc[r];
}

__global__ void merge(const float* partial,half* out,int tiles,const int64_t* pos,bool paged) {
    int t=threadIdx.x, h=blockIdx.x;
    int count=paged ? tiles : min(tiles,1+int(pos[h/32])/Tile);
    const float* src=partial+h*tiles*Stride;
    float peak=-CUDART_INF_F;
    for (int j=t%32;j<count;j+=32) peak=fmaxf(peak,src[j*Stride+D]);
    peak=max32(peak);
    float num=0,den=0;
    #pragma unroll 4
    for (int j=0;j<count;j++) {
        float v=src[j*Stride+t], mx=src[j*Stride+D], sum=src[j*Stride+D+1];
        float scale=__expf(mx-peak);
        num+=scale*v;
        den+=scale*sum;
    }
    out[h*D+t]=__float2half_rn(num/den);
}
} // namespace

void attend(const half* q,half* out,float* tmp,const int64_t* pos,Bank b,int m,cudaStream_t stream) {
    dim3 grid(b.tiles(),8,m);
    if (b.local && m>=2 && m<=4 && reuse_pages) {
        grid.z=1;
        if (m==4) verify_tile<4><<<grid,D,0,stream>>>(q,tmp,pos,b);
        else if (m==3) verify_tile<3><<<grid,D,0,stream>>>(q,tmp,pos,b);
        else verify_tile<2><<<grid,D,0,stream>>>(q,tmp,pos,b);
    } else if (b.local) partition<true><<<grid,D,0,stream>>>(q,tmp,pos,b);
    else partition<false><<<grid,D,0,stream>>>(q,tmp,pos,b);
    merge<<<32*m,D,0,stream>>>(tmp,out,b.tiles(),pos,b.local!=nullptr);
}

