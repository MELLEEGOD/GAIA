#pragma once
#include <cuda_runtime_api.h>

struct Projections {
    const void* weights[3];
    const void* scales[3];
    void* outputs[3];
    int cols[3];
};

cudaError_t prefill_mma(const void*, Projections, int, int, cudaStream_t);
