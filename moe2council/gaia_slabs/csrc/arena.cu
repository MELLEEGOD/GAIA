#include "arena.h"
#include <cuda/atomic>
#include <stdexcept>

static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

// One outstanding scan. Release on the transfer stream only after the
// index upload. Replay takes a whole snapshot or keeps the old table.
// The next scan's query event fences consumption before buffer reuse.
__global__ void exchange_table(int* inbox, int* current, int count, bool publish) {
    cuda::atomic_ref<int, cuda::thread_scope_device> ready(inbox[count]);
    if (publish) {
        if (!threadIdx.x) ready.store(1, cuda::memory_order_release);
        return;
    }
    __shared__ int take;
    if (!threadIdx.x) take = ready.exchange(0, cuda::memory_order_acquire);
    __syncthreads();
    if (take)
        for (int i=threadIdx.x; i<count; i+=blockDim.x) current[i]=inbox[i];
}

void page_table(int* inbox, int* current, int count, bool publish, cudaStream_t stream) {
    exchange_table<<<1,256,0,stream>>>(inbox, current, count, publish);
    check(cudaGetLastError());
}

// One block per HND page pair. Hits never access the PCIe mapping.
// The caller advances the resident table on this same stream after the grid.
__global__ void fetch(const uint4* chart, uint4* spot, const int* ids, const int* resident,
                      int heads, int capacity, int pages, int page) {
    int i = blockIdx.x, start = ids[i];
    if (start == resident[i] || start < 0 || start > capacity-page) return;
    int head = i/pages, bank = head + head/heads*heads;
    for (int kv=0; kv<2; ++kv) {
        int b = bank+kv*heads;
        int src = (b*capacity+start)*16;
        int dst = (b*pages+i%pages)*page*16;
        for (int j=threadIdx.x; j<page*16; j+=blockDim.x)
            spot[dst+j] = chart[src+j];
    }
}

void fetch_pages(const void* chart, void* spot, const int* ids, const int* resident,
                 int count, int heads, int capacity, int pages, int page, cudaStream_t stream) {
    fetch<<<count,128,0,stream>>>((const uint4*)chart, (uint4*)spot, ids, resident,
                                heads, capacity, pages, page);
    check(cudaGetLastError());
}

Arena::Arena(int64_t bytes, cudaStream_t compute) : compute_stream_(compute) {
    try {
        check(cudaStreamCreateWithFlags(&transfer_stream_, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming));
        check(cudaMalloc(&base, bytes));
    } catch (...) {
        destroy();
        throw;
    }
}

void Arena::destroy() noexcept {
    if (base) cudaFree(base);
    if (consumed) cudaEventDestroy(consumed);
    if (uploaded) cudaEventDestroy(uploaded);
    if (transfer_stream_) cudaStreamDestroy(transfer_stream_);
}

Arena::~Arena() { destroy(); }

void Arena::upload(void* dst, const void* src, int64_t bytes) {
    check(cudaEventRecord(consumed, compute_stream_));
    check(cudaStreamWaitEvent(transfer_stream_, consumed, 0));
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, transfer_stream_));
    check(cudaEventRecord(uploaded, transfer_stream_));
    check(cudaStreamWaitEvent(compute_stream_, uploaded, 0));
}

// Staging is already queued on transfer_stream_. Fence both the last reader
// of the old factors and the first reader of the new ones.
void Arena::patch(void* dst, const void* staged, int64_t bytes) {
    check(cudaEventRecord(consumed, compute_stream_));
    check(cudaStreamWaitEvent(transfer_stream_, consumed, 0));
    check(cudaMemcpyAsync(dst, staged, bytes, cudaMemcpyDeviceToDevice, transfer_stream_));
    check(cudaEventRecord(uploaded, transfer_stream_));
    check(cudaStreamWaitEvent(compute_stream_, uploaded, 0));
}

// Head-strided D2H on the producer stream. No pageable temporary or host wait.
void Arena::offload(void* dst, const void* src, int capacity, int count, int heads) {
    constexpr size_t row = 128 * sizeof(uint16_t);
    check(cudaMemcpy2DAsync(dst, capacity * row, src, count * row,
                            count * row, heads, cudaMemcpyDeviceToHost, compute_stream_));
}
