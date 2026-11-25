#include "slab_allocator.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <stdexcept>
#include <cmath>

void write_slab_scalar_cuda(void* target, float value, cudaStream_t stream);

namespace {
constexpr std::int32_t free_page = -1;

std::size_t checked_page_count(std::size_t page_bytes) {
    if (page_bytes == 0 || page_bytes > StaticSlabAllocator::pool_bytes ||
        page_bytes % StaticSlabAllocator::fp16_bytes != 0) {
        throw std::invalid_argument("Page size must be an even byte count within the 2 GB pool");
    }
    return StaticSlabAllocator::pool_bytes / page_bytes;
}

void require_uncaptured(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) {
        throw std::runtime_error("Slab mutation requires streams outside CUDA graph capture");
    }
}
}

StaticSlabAllocator::StaticSlabAllocator(std::size_t page_bytes) : page_bytes_(page_bytes) {
    const auto count = checked_page_count(page_bytes_);
    owners_.assign(count, free_page);
    free_pages_.reserve(count);
    for (auto page = count; page > 0; --page) {
        free_pages_.push_back(static_cast<std::int32_t>(page - 1));
    }

    C10_CUDA_CHECK(cudaGetDevice(&device_));
    try {
        // Cached PyTorch tensors can outlive this allocator and still name its stream.
        compute_stream_ = c10::cuda::getStreamFromPool(false, device_).stream();
        C10_CUDA_CHECK(cudaStreamCreateWithFlags(&transfer_stream_, cudaStreamNonBlocking));
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&compute_ready_, cudaEventDisableTiming));
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&transfer_done_, cudaEventDisableTiming));
        C10_CUDA_CHECK(cudaMalloc(&pool_, pool_bytes));
        C10_CUDA_CHECK(cudaMemsetAsync(pool_, 0, pool_bytes, compute_stream_));
    } catch (...) {
        destroy_resources();
        throw;
    }
}

StaticSlabAllocator::~StaticSlabAllocator() noexcept {
    int previous_device;
    const auto get_device = cudaGetDevice(&previous_device);
    C10_CUDA_CHECK_WARN(get_device);
    if (get_device != cudaSuccess) {
        return;
    }
    if (previous_device != device_) {
        const auto set_device = cudaSetDevice(device_);
        C10_CUDA_CHECK_WARN(set_device);
        if (set_device != cudaSuccess) {
            return;
        }
    }
    destroy_resources();
    if (previous_device != device_) {
        C10_CUDA_CHECK_WARN(cudaSetDevice(previous_device));
    }
}

void StaticSlabAllocator::destroy_resources() noexcept {
    // cudaFree for cudaMalloc storage can wait for outstanding work at teardown.
    if (pool_) C10_CUDA_CHECK_WARN(cudaFree(pool_));
    if (transfer_done_) C10_CUDA_CHECK_WARN(cudaEventDestroy(transfer_done_));
    if (compute_ready_) C10_CUDA_CHECK_WARN(cudaEventDestroy(compute_ready_));
    if (transfer_stream_) C10_CUDA_CHECK_WARN(cudaStreamDestroy(transfer_stream_));
}

void StaticSlabAllocator::check_patch_state() const {
    if (patch_failed_) {
        throw std::runtime_error("Slab allocator cannot be used after CUDA hot patch submission failed");
    }
}

std::unique_lock<std::recursive_mutex> StaticSlabAllocator::lock_compute_stream() {
    std::unique_lock<std::recursive_mutex> lock(submission_mutex_);
    check_patch_state();
    return lock;
}

void* StaticSlabAllocator::acquire_slab(std::int32_t ring_id) {
    std::lock_guard<std::mutex> lock(pages_mutex_);
    check_patch_state();
    if (ring_id < 0) {
        throw std::invalid_argument("Ring ID must be nonnegative");
    }
    if (free_pages_.empty()) {
        throw std::runtime_error("Static slab pool exhausted");
    }
    const auto page = free_pages_.back();
    free_pages_.pop_back();
    owners_[page] = ring_id;
    return static_cast<char*>(pool_) + static_cast<std::size_t>(page) * page_bytes_;
}

std::int32_t StaticSlabAllocator::page_id(const void* page) const {
    const auto offset = reinterpret_cast<std::uintptr_t>(page) -
                        reinterpret_cast<std::uintptr_t>(pool_);
    if (offset >= page_count() * page_bytes_ || offset % page_bytes_ != 0) {
        throw std::invalid_argument("Pointer does not identify a slab page");
    }
    return static_cast<std::int32_t>(offset / page_bytes_);
}

void StaticSlabAllocator::check_live_page(std::int32_t page) const {
    if (page < 0 || static_cast<std::size_t>(page) >= page_count()) {
        throw std::out_of_range("Slab page ID is out of range");
    }
    if (owners_[page] == free_page) {
        throw std::invalid_argument("Slab page is not acquired");
    }
}

void StaticSlabAllocator::release_slab(std::int32_t page_id) {
    const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device_));
    require_uncaptured(compute_stream_);
    // The owning stream orders the scrub after the previous lease's reads and
    // before any later use. No host wait is needed to recycle the lease.
    auto submission_lock = lock_compute_stream();
    std::lock_guard<std::mutex> lock(pages_mutex_);
    check_live_page(page_id);
    auto* page = static_cast<char*>(pool_) + static_cast<std::size_t>(page_id) * page_bytes_;
    C10_CUDA_CHECK(cudaMemsetAsync(page, 0, page_bytes_, compute_stream_));
    owners_[page_id] = free_page;
    free_pages_.push_back(page_id);
}

void StaticSlabAllocator::write_scalar(std::int32_t page_id, std::int64_t offset, double value,
                                      std::optional<std::int32_t> expected_ring_id) {
    if (offset < 0 || static_cast<std::uint64_t>(offset) >= page_bytes_ / fp16_bytes ||
        !std::isfinite(value) || std::abs(value) > 65504.0) {
        throw std::invalid_argument("Use an in-bounds scalar offset and finite FP16 value");
    }
    auto submission_lock = lock_compute_stream();
    {
        std::lock_guard<std::mutex> lock(pages_mutex_);
        check_live_page(page_id);
        if (expected_ring_id && owners_[page_id] != *expected_ring_id) {
            throw std::invalid_argument("Slab page is no longer owned by the scalar target ring");
        }
    }
    const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device_));
    require_uncaptured(compute_stream_);
    auto* target = static_cast<char*>(pool_) + static_cast<std::size_t>(page_id) * page_bytes_
                   + static_cast<std::size_t>(offset) * fp16_bytes;
    write_slab_scalar_cuda(target, static_cast<float>(value), compute_stream_);
}

void* StaticSlabAllocator::checked_slab(std::int32_t page_id,
                                       std::optional<std::int32_t> expected_ring_id) {
    std::lock_guard<std::mutex> lock(pages_mutex_);
    check_live_page(page_id);
    if (expected_ring_id && owners_[page_id] != *expected_ring_id) {
        throw std::invalid_argument("Slab page is no longer owned by the projection target ring");
    }
    return static_cast<char*>(pool_) + static_cast<std::size_t>(page_id) * page_bytes_;
}

void StaticSlabAllocator::atomic_hot_patch_slab(
        std::int32_t target_page_id, const void* staging_ptr, std::size_t copy_bytes,
        std::optional<cudaStream_t> producer, std::optional<cudaStream_t> storage_lifetime_stream,
        std::optional<std::int32_t> expected_ring_id) {
    auto lock = lock_compute_stream();
    {
        std::lock_guard<std::mutex> page_lock(pages_mutex_);
        check_live_page(target_page_id);
        if (expected_ring_id && owners_[target_page_id] != *expected_ring_id) {
            throw std::invalid_argument("Slab page is no longer owned by the patch target ring");
        }
    }
    if (!staging_ptr || copy_bytes == 0 || copy_bytes > page_bytes_ || copy_bytes % fp16_bytes != 0) {
        throw std::invalid_argument("Hot patch requires a nonempty FP16 source that fits in the page");
    }
    const auto source = reinterpret_cast<std::uintptr_t>(staging_ptr);
    const auto pool = reinterpret_cast<std::uintptr_t>(pool_);
    if ((source >= pool && source - pool < pool_bytes) ||
        (source < pool && pool - source < copy_bytes)) {
        throw std::invalid_argument("Hot patch staging storage must be outside the slab pool");
    }

    const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device_));
    cudaPointerAttributes attributes{};
    C10_CUDA_CHECK(cudaPointerGetAttributes(&attributes, staging_ptr));
    if (attributes.type != cudaMemoryTypeHost &&
        (attributes.type != cudaMemoryTypeDevice || attributes.device != device_)) {
        throw std::invalid_argument("Hot patch staging must be pinned host or same-device CUDA memory");
    }
    require_uncaptured(compute_stream_);
    if (producer && *producer != compute_stream_) require_uncaptured(*producer);
    if (storage_lifetime_stream && storage_lifetime_stream != producer) {
        require_uncaptured(*storage_lifetime_stream);
    }

    auto* target = static_cast<char*>(pool_) + static_cast<std::size_t>(target_page_id) * page_bytes_;
    try {
        if (producer && *producer != compute_stream_) {
            C10_CUDA_CHECK(cudaEventRecord(compute_ready_, *producer));
            C10_CUDA_CHECK(cudaStreamWaitEvent(transfer_stream_, compute_ready_, 0));
        }
        // A wait snapshots its event record, so the producer wait keeps its original dependency.
        C10_CUDA_CHECK(cudaEventRecord(compute_ready_, compute_stream_));
        C10_CUDA_CHECK(cudaStreamWaitEvent(transfer_stream_, compute_ready_, 0));
        C10_CUDA_CHECK(cudaMemcpyAsync(target, staging_ptr, copy_bytes, cudaMemcpyDefault, transfer_stream_));
        C10_CUDA_CHECK(cudaEventRecord(transfer_done_, transfer_stream_));
        C10_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, transfer_done_, 0));
        if (producer && *producer != compute_stream_) {
            C10_CUDA_CHECK(cudaStreamWaitEvent(*producer, transfer_done_, 0));
        }
        if (storage_lifetime_stream && storage_lifetime_stream != producer) {
            C10_CUDA_CHECK(cudaStreamWaitEvent(*storage_lifetime_stream, transfer_done_, 0));
        }
    } catch (...) {
        patch_failed_ = true;
        throw;
    }
}
