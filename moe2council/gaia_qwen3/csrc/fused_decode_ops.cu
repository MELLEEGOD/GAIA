#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "decode.h"

namespace {
__device__ __forceinline__ float sum32(float x) {
    #pragma unroll
    for (int i=16; i; i/=2) x += __shfl_down_sync(0xffffffff, x, i);
    return x;
}

struct alignas(16) Pack { half2 v[4]; };

// All ranks are published between replays. No adapter launches, intermediate
// global writes or factor reads on a layer with no attached ring.
__device__ void ring_delta(Pack& delta, Ring ring, int rank, float* scratch) {
    int t=threadIdx.x, warp=t/32, lane=t%32;
    int width=rank<0 ? FF : H;
    const half* a=rank<0 ? ring.down : ring.a;
    const half* x=(rank<0 ? ring.z : ring.x)+blockIdx.x*width;
    float2 acc[4]={};
    for (int start=0; start<abs(rank); start+=10) {
        int count=min(10,abs(rank)-start);
        if (warp<count) {
            float dot=0;
            for (int j=lane; j<width; j+=32)
                dot=fmaf(__half2float(x[j]),__half2float(a[(start+warp)*width+j]),dot);
            dot=sum32(dot);
            if (!lane) scratch[warp]=__half2float(__float2half_rn(dot));
        }
        __syncthreads();
        for (int j=0; j<count; ++j) {
            Pack b=reinterpret_cast<const Pack*>(ring.bt+(start+j)*H)[t];
            #pragma unroll
            for (int i=0; i<4; ++i) {
                float2 f=__half22float2(b.v[i]);
                acc[i].x+=f.x*scratch[j];
                acc[i].y+=f.y*scratch[j];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0; i<4; ++i) {
        float2 d=__half22float2(delta.v[i]);
        delta.v[i]=__floats2half2_rn(d.x+acc[i].x,d.y+acc[i].y);
    }
}

__global__ void fused_add_rms_norm(Pack* h, const Pack* delta, const Pack* weight,
                                   Pack* out, float eps, Ring ring, Pack* tap) {
    __shared__ float partial[10];
    int t=threadIdx.x, idx=blockIdx.x*320+t;
    Pack row=h[idx], w=weight[t];
    if (delta) {
        Pack d=delta[idx];
        int rank=ring.active ? *ring.active : 0;
        if (rank) ring_delta(d,ring,rank,partial);
        #pragma unroll
        for (int i=0; i<4; ++i) row.v[i]=__hadd2(row.v[i],d.v[i]);
        h[idx]=row;
    }
    if (tap) tap[blockIdx.x*960+t]=row;
    float ss=0;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        float2 p=__half22float2(row.v[i]);
        ss+=p.x*p.x+p.y*p.y;
    }
    ss=sum32(ss);
    if (!(t%32)) partial[t/32]=ss;
    __syncthreads();
    if (t<32) {
        float s=sum32(t<10 ? partial[t] : 0.f);
        if (!t) partial[0]=rsqrtf(s/H+eps);
    }
    __syncthreads();
    #pragma unroll
    for (int i=0; i<4; ++i) {
        float2 p=__half22float2(row.v[i]);
        row.v[i]=__hmul2(__floats2half2_rn(p.x*partial[0],p.y*partial[0]),w.v[i]);
    }
    out[idx]=row;
}

__device__ __forceinline__ half2 norm(float2 v,float r,half2 weight) {
    return __hmul2(__floats2half2_rn(v.x*r,v.y*r),weight);
}

// One CTA per token. The same 64 frequencies serve all 40 heads.
// Keep the HF FP16 rounding points after normalization and rotary products.
__global__ void fused_qk_norm_rope_kv(half2* q,const half2* k,const half2* v,
        const half2* qw,const half2* kw,const float* table,const int64_t* pos,
        Bank b,float eps) {
    int t=threadIdx.x, m=blockIdx.x, lane=t%32, p=int(pos[m]);
    if (p<0 || p>=b.capacity) return;
    __shared__ half2 cs[64];
    if (t<64) cs[t]=__float22half2_rn(reinterpret_cast<const float2*>(table+p*128)[t]);
    __syncthreads();
    half2 c=cs[lane], s=cs[32+lane];
    for (int head=t/32; head<40; head+=16) {
        bool key=head>=32;
        int h=key ? head-32 : head;
        int i=(m*(key ? 8 : 32)+h)*64+lane;
        auto src=key ? k : q;
        auto w=key ? kw : qw;
        float2 a=__half22float2(src[i]), d=__half22float2(src[i+32]);
        float ss=sum32(a.x*a.x+a.y*a.y+d.x*d.x+d.y*d.y);
        float r=rsqrtf(__shfl_sync(0xffffffff,ss,0)/128.f+eps);
        half2 lo=norm(a,r,w[lane]), hi=norm(d,r,w[32+lane]);
        half2 x=__hsub2_rn(__hmul2_rn(lo,c),__hmul2_rn(hi,s));
        half2 y=__hadd2_rn(__hmul2_rn(hi,c),__hmul2_rn(lo,s));
        if (key) {
            int dst=(b.local ? h*4+m : p*8+h)*64+lane;
            auto keys=reinterpret_cast<half2*>(b.key);
            auto vals=reinterpret_cast<half2*>(b.value);
            keys[dst]=x; keys[dst+32]=y;
            vals[dst]=v[i]; vals[dst+32]=v[i+32];
        } else {
            q[i]=x; q[i+32]=y;
            if (b.queries) {
                int dst=((h/4*gridDim.x+m)*4+h%4)*64+lane;
                auto queries=reinterpret_cast<float2*>(b.queries);
                queries[dst]=__half22float2(x);
                queries[dst+32]=__half22float2(y);
            }
        }
    }
}

__global__ void fused_silu_mul(Pack* gate,const Pack* up) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    Pack g=gate[t], u=up[t];
    #pragma unroll
    for (int i=0;i<4;i++) {
        float2 f=__half22float2(g.v[i]);
        g.v[i]=__hmul2(__floats2half2_rn(f.x/(1+expf(-f.x)),f.y/(1+expf(-f.y))),u.v[i]);
    }
    gate[t]=g;
}
} // namespace

void add_norm(half* h,const half* delta,const half* w,half* out,int m,float eps,
              cudaStream_t stream,Ring ring,half* tap) {
    fused_add_rms_norm<<<m,320,0,stream>>>((Pack*)h,(const Pack*)delta,(const Pack*)w,
                                         (Pack*)out,eps,ring,(Pack*)tap);
}

void rotate_kv(half* q,const half* k,const half* v,const half* qw,const half* kw,
               const float* table,const int64_t* pos,Bank b,int m,float eps,cudaStream_t stream) {
    fused_qk_norm_rope_kv<<<m,512,0,stream>>>((half2*)q,(const half2*)k,(const half2*)v,
        (const half2*)qw,(const half2*)kw,table,pos,b,eps);
}

void swiglu(half* gate,const half* up,int m,cudaStream_t stream) {
    fused_silu_mul<<<m*19,64,0,stream>>>((Pack*)gate,(const Pack*)up);
}

