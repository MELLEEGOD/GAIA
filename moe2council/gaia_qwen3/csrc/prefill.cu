#include "decode.h"

// One aligned word expands to four values in each half of a group.
// Inject mantissas into 1024.0, then subtract 1032.0 to sign-center.
__device__ __forceinline__ half2 pair4(unsigned x, half2 scale) {
    unsigned bits = (x & 0x000f000fu) | 0x64006400u;
    half2 v = __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
    return __hmul2(__hsub2(v, __float2half2_rn(1032.f)), scale);
}

__global__ void expand(const unsigned* w, const half* scales, half2* out) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned x = w[i];
    half2 scale = __half2half2(scales[i/8]);
    int j = (i/8)*32 + 2*(i%8);
    #pragma unroll
    for (int p=0; p<2; ++p) {
        half2 a = pair4(x,scale), b = pair4(x>>8,scale);
        out[j] = __lows2half2(a,b);
        out[j+1] = __highs2half2(a,b);
        x >>= 4;
        j += 16;
    }
}

void unpack4(const void* w, const void* scales, void* dst, int elements, cudaStream_t stream) {
    expand<<<elements/2048,256,0,stream>>>((const unsigned*)w,(const half*)scales,(half2*)dst);
}

// Match ATen's four independent FP32 sums per lane and its warp reduction.
__global__ void rms_hidden(const uint2* input, const uint2* weight, uint2* output) {
    int lane=threadIdx.x, row=blockIdx.x*4+threadIdx.y;
    int offset=row*(H/4)+lane;
    float sum[4]={};
    uint2 a[H/128];
    #pragma unroll
    for (int i=0;i<H/128;i++) {
        a[i]=input[offset+i*32];
        #pragma unroll
        for (int j=0;j<4;j++) {
            float x=__half2float(reinterpret_cast<half*>(&a[i])[j]);
            sum[j]+=x*x;
        }
    }
    float total=sum[0]+sum[1]+sum[2]+sum[3];
    for (int d=1;d<32;d*=2) total+=__shfl_down_sync(0xffffffff,total,d);
    float inv=rsqrtf(__fmul_rn(__shfl_sync(0xffffffff,total,0),1.f/H)+1.e-6f);
    #pragma unroll
    for (int i=0;i<H/128;i++) {
        uint2 w=weight[lane+i*32];
        #pragma unroll
        for (int j=0;j<4;j++) {
            half& x=reinterpret_cast<half*>(&a[i])[j];
            x=__hmul(__float2half_rn(__half2float(x)*inv),reinterpret_cast<half*>(&w)[j]);
        }
        output[offset+i*32]=a[i];
    }
}

void prefill_norm(const void* x, const void* w, void* y, int m, cudaStream_t stream) {
    rms_hidden<<<m/4,dim3(32,4),0,stream>>>((const uint2*)x,(const uint2*)w,(uint2*)y);
}

// One warp per head. Match the FP32 reduction tree and all eager FP16 roundings.
__global__ void rotate_store(half* q, const half* k, const half* v,
        const half* qw, const half* kw, const half* cos, const half* sin,
        half* keys, half* values, half* chart, int stride, int step,
        int start, int anchors, int window, int capacity, half* grouped) {
    int t = blockIdx.x, head = blockIdx.y*8 + threadIdx.y, lane = threadIdx.x;
    bool query = head < 32;
    int h = query ? head : head-32;
    int base = (t*(query ? 32 : 8)+h)*D;
    auto src = (query ? q : k)+base;
    auto w = query ? qw : kw;
    float sum = 0.f;
    float a[4];
    #pragma unroll
    for (int i=0; i<4; ++i) {
        a[i] = __half2float(src[lane+32*i]);
        sum += a[i]*a[i];
    }
    #pragma unroll
    for (int d=1; d<32; d*=2)
        sum += __shfl_down_sync(0xffffffff,sum,d);
    float inv = rsqrtf(__shfl_sync(0xffffffff,sum,0)/128.f+1.e-6f);
    int pos = start+t;
    int slot = window && pos>=anchors ? anchors+(pos-anchors)%window : pos;
    int offset = h*stride+slot*step;
    #pragma unroll
    for (int i=0; i<2; ++i) {
        int j = lane+32*i;
        half x = __hmul(__float2half_rn(a[i]*inv), w[j]);
        half y = __hmul(__float2half_rn(a[i+2]*inv), w[j+64]);
        half c = cos[t*D+j], s = sin[t*D+j];
        half lo = __hsub_rn(__hmul_rn(x,c), __hmul_rn(y,s));
        half hi = __hadd_rn(__hmul_rn(y,c), __hmul_rn(x,s));
        if (query) {
            half* dst = grouped ? grouped+((h/4*gridDim.x+t)*4+h%4)*D : q+base;
            dst[j] = lo;
            dst[j+64] = hi;
        } else {
            keys[offset+j] = lo;
            keys[offset+j+64] = hi;
            values[offset+j] = v[base+j];
            values[offset+j+64] = v[base+j+64];
            if (chart) {
                int dst = (h*capacity+pos)*D+j;
                chart[dst] = lo;
                chart[dst+64] = hi;
                chart[dst+8*capacity*D] = v[base+j];
                chart[dst+8*capacity*D+64] = v[base+j+64];
            }
        }
    }
}

void rotate_kv(void* q, void* k, void* v, void* qw, void* kw, void* cos, void* sin,
        void* keys, void* values, void* chart, int stride, int step, int start,
        int anchors, int window, int capacity, int count, void* grouped, cudaStream_t stream) {
    rotate_store<<<dim3(count,5),dim3(32,8),0,stream>>>((half*)q,(half*)k,(half*)v,
        (half*)qw,(half*)kw,(half*)cos,(half*)sin,(half*)keys,(half*)values,(half*)chart,
        stride,step,start,anchors,window,capacity,(half*)grouped);
}
