#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

struct Arena {
    void* base = nullptr;
    cudaStream_t compute_stream_, transfer_stream_ = nullptr;
    cudaEvent_t consumed = nullptr, uploaded = nullptr;
    Arena(int64_t bytes, cudaStream_t compute);
    ~Arena();
    void upload(void* dst, const void* src, int64_t bytes);
    void patch(void* dst, const void* staged, int64_t bytes);
    void offload(void* dst, const void* src, int capacity, int count, int heads);
private:
    void destroy() noexcept;
};

// Packed key components only. All FP16 values are moved as opaque half words.
void pack_range(const uint16_t* chart, uint8_t* index, int layers, int heads,
                int capacity, int start, int stop);
int scan(const uint16_t* chart, uint8_t* index, const float* queries,
          uint16_t* staging, int* selected, int layers, int heads, int capacity,
          int indexed, int length, int first, int stop, int page, int k,
          int query_count, int threads, int focus, float* ema,
          const int* resident, int64_t* slots, int stride, int pins, int retained);
int find_focus(const uint16_t* chart, uint8_t* index, const float* probes,
               const float* rope, int heads, int capacity, int first, int stop, int count);

void fetch_pages(const void* chart, void* spot, const int* ids, const int* resident,
                 int count, int heads, int capacity, int pages, int page, cudaStream_t stream);
void page_table(int* inbox, int* current, int count, bool publish, cudaStream_t stream);
