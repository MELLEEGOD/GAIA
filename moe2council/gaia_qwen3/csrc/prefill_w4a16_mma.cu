#include <cuda_runtime.h>
#include "prefill_w4a16_mma.h"
#include <type_traits>
#include <cuda_fp16.h>

namespace {
// Each group packs k and k+32 into one byte. Use the half ULP at 64
// for high nibbles and at 1024 for low nibbles.
template<bool High>
__device__ __forceinline__ unsigned pair_bits(unsigned x, half2 scale) {
    unsigned bits = High ? (x & 0x00f000f0u) | 0x54005400u
                         : (x & 0x000f000fu) | 0x64006400u;
    half2 value = __hmul2(__hsub2(*reinterpret_cast<half2*>(&bits),
                                 __float2half2_rn(High ? 72.f : 1032.f)),scale);
    return *reinterpret_cast<unsigned*>(&value);
}

template<bool High>
__device__ __forceinline__ uint4 expand8(unsigned x, unsigned y, half2 s) {
    x=__byte_perm(x,x,0x3120);
    y=__byte_perm(y,y,0x3120);
    return make_uint4(pair_bits<High>(x,s),pair_bits<High>(x>>8,s),
                      pair_bits<High>(y,s),pair_bits<High>(y>>8,s));
}

__device__ __forceinline__ uint4 fragment(unsigned address) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(address) : "memory");
    return v;
}

// XOR each row's eight 16-byte vectors so each ldmatrix reads distinct banks.
__device__ __forceinline__ int index8(int row, int col) {
    return row*8 + ((row&7)^col);
}

constexpr int Bytes=2*2*128*64*sizeof(half);
template<bool RoundParts>
__global__ __launch_bounds__(256) void w4_mma(const uint4* __restrict__ x,
        Projections matrices, int m, int k) {
    extern __shared__ uint4 storage[];
    int t=threadIdx.x, lane=t%32, warp=t/32;
    // One launch for Q/K/V or gate/up fills the last wave of small projections.
    int row=blockIdx.x*128, col=blockIdx.y*128;
    int which=0;
    if (col>=matrices.cols[0]) {
        col-=matrices.cols[0];
        which=1;
        if (col>=matrices.cols[1]) {
            col-=matrices.cols[1];
            which=2;
        }
    }
    int n=matrices.cols[which];
    const uint4* w=(const uint4*)matrices.weights[which];
    const half* scales=(const half*)matrices.scales[which];
    half* y=(half*)matrices.outputs[which];
    // CUDA 12.6 cuBLASLt sm75 uses in-place split-K for the 256-row
    // products. Keep its FP16 roundings in registers between FP32 dots.
    int groups=k/64;
    int splits=m==128 ? (n==4096 ? 2 : n==1024 ? 4 : 1) : (n<=2560 ? 5 : 1);
    int step=(groups+splits-1)/splits;
    int wm=(warp/4)*64, wn=(warp%4)*32;
    int wr=t/16*8+t%8, wc=t/8%2*2;
    unsigned a0=__cvta_generic_to_shared(storage+index8(wm+lane,0));
    unsigned b0=__cvta_generic_to_shared(storage+1024+index8(wn+lane,0));
    using Partial=typename std::conditional<RoundParts,float2,half2>::type;
    Partial partial[8][4];

    int base=0;
    float sums[4][4][4]={};
    uint4 a[4], b;
    half scale;
    auto load=[&](int g) {
        b=w[((col+wr)*groups+g)*2+wc/2];
        scale=scales[(col+wr)*groups+g];
        #pragma unroll
        for (int i=0;i<4;i++) {
            int r=min(row+t/8+i*32,m-1);
            a[i]=x[(r*groups+g)*8+t%8];
        }
    };
    auto store=[&](int g) {
        uint4* dst=storage+(g&1)*2048;
        #pragma unroll
        for (int i=0;i<4;i++)
            dst[index8(t/8+i*32,t%8)]=a[i];
        half2 s=__half2half2(scale);
        dst[1024+index8(wr,wc)]=expand8<false>(b.x,b.y,s);
        dst[1024+index8(wr,wc+1)]=expand8<false>(b.z,b.w,s);
        dst[1024+index8(wr,wc+4)]=expand8<true>(b.x,b.y,s);
        dst[1024+index8(wr,wc+5)]=expand8<true>(b.z,b.w,s);
    };
    load(base);
    store(base);
    // Prefetch the next group during eight K=8 steps on the opposite page.
    #pragma unroll 1
    for (int g=base;g<groups;++g) {
        __syncthreads();
        load(min(g+1,groups-1));
        unsigned page=(g&1)*32768;
        #pragma unroll
        for (int p=0;p<8;p++) {
            uint4 lo=fragment((a0+page)^(p*16));
            uint4 hi=fragment((a0+page+4096)^(p*16));
            uint4 right=fragment((b0+page)^(p*16));
            unsigned left[]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
            unsigned rhs[]={right.x,right.y,right.z,right.w};
            #pragma unroll
            for (int i=0;i<4;i++) {
                #pragma unroll
                for (int j=0;j<4;j++) {
                    auto& s=sums[i][j];
                    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                        : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
                        : "r"(left[2*i]),"r"(left[2*i+1]),"r"(rhs[j]));
                }
            }
        }
        store(g+1);
        if (g+1==base+step || g+1==groups) {
            #pragma unroll
            for (int i=0;i<8;i++) {
                #pragma unroll
                for (int j=0;j<4;j++) {
                    float* s=sums[i/2][j]+2*(i%2);
                    if constexpr (RoundParts) {
                        float2 prev=base ? partial[i][j] : make_float2(0,0);
                        float2 cur=__half22float2(__floats2half2_rn(s[0],s[1]));
                        partial[i][j]=make_float2(prev.x+cur.x,prev.y+cur.y);
                    } else {
                        float2 prev=base ? __half22float2(partial[i][j]) : make_float2(0,0);
                        partial[i][j]=__floats2half2_rn(s[0]+prev.x,s[1]+prev.y);
                    }
                    s[0]=s[1]=0.f;
                }
            }
            base+=step;
        }
    }
    #pragma unroll
    for (int i=0;i<8;i++) {
        int r=row+wm+lane/4+i*8;
        if (r<m) {
            #pragma unroll
            for (int j=0;j<4;j++) {
                auto dst=reinterpret_cast<half2*>(y+r*n+col+wn+j*8+lane%4*2);
                if constexpr (RoundParts) *dst=__float22half2_rn(partial[i][j]);
                else *dst=partial[i][j];
            }
        }
    }
}
}

cudaError_t prefill_mma(const void* x, Projections matrices, int m, int k, cudaStream_t stream) {
    int total=matrices.cols[0]+matrices.cols[1]+matrices.cols[2];
    auto kernel=m==128 && matrices.cols[0]==1024 ? w4_mma<true> : w4_mma<false>;
    cudaError_t status=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,Bytes);
    if (status!=cudaSuccess) return status;
    kernel<<<dim3((m+127)/128,total/128),256,Bytes,stream>>>((const uint4*)x,matrices,m,k);
    return cudaGetLastError();
}
