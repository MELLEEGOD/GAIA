#pragma once
#include <cuda_runtime_api.h>
#include <stdint.h>

#include <cuda_fp16.h>
using F16 = __half;
constexpr int H=2560, Q=4096, KV=1024, FF=9728, D=128, L=36, Tile=64;
struct Ring {
    const int* active = nullptr; // negative means use the final post-SwiGLU A
    const F16 *a=nullptr, *bt=nullptr, *down=nullptr, *x=nullptr, *z=nullptr;
};

struct Bank {
    F16 *key, *value; // static [capacity,8,128] or staged [8,4,128]
    const F16 *local=nullptr, *spot=nullptr, *tail=nullptr;
    const float* bias=nullptr;
    float* queries=nullptr;
    const int64_t *slots=nullptr, *published=nullptr;
    int capacity, local_size=0, spot_size=0, tail_size=0;
    int tiles() const {
        return ((local ? local_size+spot_size+4+tail_size : capacity)+Tile-1)/Tile;
    }
};

void prepare_four(const void*,void*,int,cudaStream_t);
void launch(const void*, const void*, const void*, void*, int, int, int, cudaStream_t, bool, bool);
void add_norm(F16*, const F16*, const F16*, F16*, int, float, cudaStream_t, Ring={}, F16* =nullptr);
void rotate_kv(F16*, const F16*, const F16*, const F16*, const F16*, const float*,
               const int64_t*, Bank, int, float, cudaStream_t);
void swiglu(F16*, const F16*, int, cudaStream_t);
void attend(const F16*, F16*, float*, const int64_t*, Bank, int, cudaStream_t);

