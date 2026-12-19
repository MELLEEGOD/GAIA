#include <cuda_fp16.h>
#include <cuda_runtime.h>

// FP16 0x6400 is 1024, ulp 1. Extract bytes 0,2 or 1,3 together.
__device__ __forceinline__ float2 pair(unsigned bits, half2 scale) {
    unsigned v = (bits & 0x000f000fU) | 0x64006400U;
    half2 q = __hsub2(*reinterpret_cast<half2*>(&v), __float2half2_rn(1032.f));
    return __half22float2(__hmul2(q, scale));
}

template<int M>
__global__ void w4(const half* __restrict__ x, const uint4* __restrict__ w,
                   const half* __restrict__ scales, half* __restrict__ y,
                   int n, int rows) {
    int lane = threadIdx.x % 32, row = blockIdx.x*4 + threadIdx.x/32;
    if (row >= rows) return;
    float acc[M] = {};
    for (int i=lane; i<n/32; i+=32) {
        uint4 tile = w[row*(n/32)+i];
        half2 s = __half2half2(scales[row*(n/64)+i/2]);
        int col = (i/2)*64 + (i%2)*16;
        #pragma unroll
        for (int half_group=0; half_group<2; ++half_group) {
            #pragma unroll
            for (int part=0; part<2; ++part) {
                uint4 a[M];
                #pragma unroll
                for (int m=0; m<M; ++m)
                    a[m] = *reinterpret_cast<const uint4*>(x + m*n + col + half_group*32 + part*8);
                #pragma unroll
                for (int j=0; j<2; ++j) {
                    unsigned bits = reinterpret_cast<unsigned*>(&tile)[part*2+j] >> (4*half_group);
                    float2 even = pair(bits, s), odd = pair(bits >> 8, s);
                    #pragma unroll
                    for (int m=0; m<M; ++m) {
                        auto p = reinterpret_cast<half2*>(&a[m]);
                        float2 u = __half22float2(p[2*j]), v = __half22float2(p[2*j+1]);
                        acc[m] += even.x*u.x + odd.x*u.y + even.y*v.x + odd.y*v.y;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m=0; m<M; ++m) {
        #pragma unroll
        for (int d=16; d; d/=2) acc[m] += __shfl_down_sync(0xffffffff, acc[m], d);
        if (!lane) y[m*rows+row] = __float2half_rn(acc[m]);
    }
}

// Each warp produces 16 channels. The two distinct uint4 loads per
// lane feed the upper and lower halves of the same MMA A fragment.
// All M columns accumulate in FP32 together, padding B to eight.
template<bool High>
__device__ __forceinline__ unsigned decode(unsigned bits, half2 scale) {
    // At 64 the half ULP is 1/16. Inject the high nibble directly,
    // sharing the byte shift with the low nibble. No scale rounding.
    unsigned v = High ? (bits & 0x00f000f0U) | 0x54005400U
                      : (bits & 0x000f000fU) | 0x64006400U;
    half2 z = __hmul2(__hsub2(*reinterpret_cast<half2*>(&v),
                              __float2half2_rn(High ? 72.f : 1032.f)), scale);
    return *reinterpret_cast<unsigned*>(&z);
}

// Coalesce all four activation rows into the MMA B operand order once.
// K/V and gate/up can reuse this same input tile. Never change packed weights.
__global__ void prepare4(const uint4* x, uint4* dst, int n) {
    int i=blockIdx.x*32+threadIdx.x;
    if (i>=n/2) return;
    int sub=i%4, r=i/16%4, tile=i/64, m=i/4%4;
    uint4 u=x[m*(n/8)+tile*16+(sub/2)*8+(sub%2)*2+(r/2)*4+r%2];
    dst[i]=make_uint4(__byte_perm(u.x,u.y,0x5410),__byte_perm(u.x,u.y,0x7632),
                      __byte_perm(u.z,u.w,0x5410),__byte_perm(u.z,u.w,0x7632));
}

void prepare_four(const void* x,void* dst,int n,cudaStream_t stream) {
    // One warp per CTA gives even the short 2560-wide input 40 CTAs.
    prepare4<<<(n+63)/64,32,0,stream>>>((const uint4*)x,(uint4*)dst,n);
}

template<int M, int W>
__global__ void reuse(const half* __restrict__ x, const uint4* __restrict__ w,
                      const half* __restrict__ scales, half* __restrict__ y,
                      int n, int rows) {
    int lane = threadIdx.x%32, warp = threadIdx.x/32;
    int group = lane/4, sub = lane%4, row = blockIdx.x*16+group;
    // Ten warps cover the hidden dimension in exactly two iterations.
    // Keep the stride constant without unrolling both tiles into registers.
    if (W==10) n=2560;
    float d[4] = {};
    #pragma unroll 1
    for (int i=warp*4+sub; i<n/32; i+=W*4) {
        const uint4 *lower=w+row*(n/32)+i, *upper=lower+8*(n/32);
        // Keep the reused activation in L1 while streaming the weights.
        constexpr bool stream_weights=M==1 && W==10;
        uint4 lo=stream_weights ? __ldcg(lower) : *lower;
        uint4 hi=stream_weights ? __ldcg(upper) : *upper;
        half2 a = __half2half2(scales[row*(n/64)+i/2]);
        half2 b = __half2half2(scales[(row+8)*(n/64)+i/2]);
        int col = (group%M)*n+(i/2)*64+(i%2)*16;
        #pragma unroll
        for (int r=0; r<4; ++r) {
            constexpr bool prepared=M==4 && W!=8;
            // Only the first M columns are live. Zero the unused B fragments.
            uint4 u;
            if (W!=8 && group>=M) u=make_uint4(0,0,0,0);
            else if (prepared) u=reinterpret_cast<const uint4*>(x)[i/4*64+r*16+(group%4)*4+sub];
            else u=*reinterpret_cast<const uint4*>(x+col+(r/2)*32+(r%2)*8);
            // Bound tensor-core truncation to a 32-element sub-dot.
            float p[4] = {};
            #pragma unroll
            for (int j=0; j<4; ++j) {
                int idx = (r%2)*2+j/2, shift = (j%2)*8;
                unsigned l = reinterpret_cast<unsigned*>(&lo)[idx] >> shift;
                unsigned h = reinterpret_cast<unsigned*>(&hi)[idx] >> shift;
                unsigned v = r<2 ? decode<false>(l,a) : decode<true>(l,a);
                unsigned z = r<2 ? decode<false>(h,b) : decode<true>(h,b);
                unsigned* t = reinterpret_cast<unsigned*>(&u)+2*(j/2);
                unsigned f = prepared ? reinterpret_cast<unsigned*>(&u)[j] : __byte_perm(t[0],t[1],j%2 ? 0x7632 : 0x5410);
                asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                    : "+f"(p[0]),"+f"(p[1]),"+f"(p[2]),"+f"(p[3])
                    : "r"(v),"r"(z),"r"(f));
            }
            #pragma unroll
            for (int j=0; j<4; ++j) d[j]+=p[j];
        }
    }
    // Single-column MMA: only lane 0 in each quad owns live results.
    // Transpose the K partitions once, then reduce in registers.
    if (M == 1 && W!=8) {
        __shared__ float partial[16][W];
        if (!sub) {
            partial[group][warp] = d[0];
            partial[group+8][warp] = d[2];
        }
        __syncthreads();
        if (threadIdx.x < 128) {
            int r = threadIdx.x/8, j=lane%8;
            float sum = partial[r][j];
            if (j+8<W) sum += partial[r][j+8];
            #pragma unroll
            for (int i=4; i; i/=2) sum += __shfl_down_sync(0xffffffff, sum, i, 8);
            if (!j) y[blockIdx.x*16+r] = __float2half_rn(sum);
        }
        return;
    }
    __shared__ float sums[W][64];
    if (sub<2) {
        *reinterpret_cast<float2*>(&sums[warp][group*4+sub*2]) = make_float2(d[0],d[1]);
        *reinterpret_cast<float2*>(&sums[warp][32+group*4+sub*2]) = make_float2(d[2],d[3]);
    }
    __syncthreads();
    if (threadIdx.x<64) {
        int t=threadIdx.x, m=t%4;
        float sum=0;
        if (W==8) {
            // Original Phase 4A reduction for opt-out graphs.
            #pragma unroll
            for (int j=0; j<8; ++j) sum+=sums[j][t];
        } else {
            // Same reduction tree as the single-column shuffle above.
            float p[8];
            #pragma unroll
            for (int j=0; j<8; ++j)
                p[j]=sums[j][t]+(j+8<W ? sums[j+8][t] : 0.f);
            sum=((p[0]+p[4])+(p[2]+p[6]))+((p[1]+p[5])+(p[3]+p[7]));
        }
        if (m<M) y[m*rows+blockIdx.x*16+t/4]=__float2half_rn(sum);
    }
}

void launch(const void* x, const void* w, const void* s, void* y,
            int m, int n, int rows, cudaStream_t stream, bool matching, bool legacy) {
    if ((!legacy || matching || m>1) && rows%16==0 && n%128==0) {
        #define MMA(M,W) reuse<M,W><<<rows/16,32*W,0,stream>>>( \
            (const half*)x, (const uint4*)w, (const half*)s, (half*)y, n, rows)
        #define DISPATCH(M) case M: \
            if (legacy) MMA(M,8); else if (n==2560) MMA(M,10); else MMA(M,16); return
        switch (m) { DISPATCH(1); DISPATCH(2); DISPATCH(3); DISPATCH(4); }
        #undef DISPATCH
        #undef MMA
    }
    #define RUN(M) case M: w4<M><<<(rows+3)/4,128,0,stream>>>( \
        (const half*)x, (const uint4*)w, (const half*)s, (half*)y, n, rows); break
    switch (m) {
        RUN(1);
        RUN(2);
        RUN(3);
        RUN(4);
    }
    #undef RUN
}
