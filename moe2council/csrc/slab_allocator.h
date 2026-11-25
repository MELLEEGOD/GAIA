#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

class StaticSlabAllocator {
public:
    static constexpr std::size_t pool_bytes = 2'000'000'000;
    static constexpr std::size_t fp16_bytes = 2;

    explicit StaticSlabAllocator(std::size_t page_bytes);
    ~StaticSlabAllocator() noexcept;
    StaticSlabAllocator(const StaticSlabAllocator&) = delete;
    StaticSlabAllocator& operator=(const StaticSlabAllocator&) = delete;

    void* acquire_slab(std::int32_t ring_id);
    void release_slab(std::int32_t page_id);
    void write_scalar(std::int32_t page_id, std::int64_t offset, double value,
                      std::optional<std::int32_t> expected_ring_id = std::nullopt);
    // Caller holds lock_compute_stream through consumption of this borrowed pointer.
    void* checked_slab(std::int32_t page_id, std::optional<std::int32_t> expected_ring_id = std::nullopt);
    std::int32_t page_id(const void* page) const;

    // A raw source must contain copy_bytes readable bytes in same-device VRAM
    // or pinned host memory. Keep it alive through the copy, and supply its
    // producer stream if writes to it are still queued.
    void atomic_hot_patch_slab(std::int32_t target_page_id, const void* staging_ptr,
                               std::size_t copy_bytes,
                               std::optional<cudaStream_t> producer = std::nullopt,
                               std::optional<cudaStream_t> storage_lifetime_stream = std::nullopt,
                               std::optional<std::int32_t> expected_ring_id = std::nullopt);

    // Hold this lock while submitting all work that accesses a borrowed page.
    std::unique_lock<std::recursive_mutex> lock_compute_stream();
    // Inspect this status with the submission lock held.
    bool patch_failed() const noexcept { return patch_failed_; }
    cudaStream_t compute_stream() const noexcept { return compute_stream_; }
    int device() const noexcept { return device_; }
    std::size_t page_bytes() const noexcept { return page_bytes_; }
    std::size_t page_count() const noexcept { return owners_.size(); }

private:
    void check_patch_state() const;
    void check_live_page(std::int32_t page_id) const;
    void destroy_resources() noexcept;

    const std::size_t page_bytes_;
    int device_ = 0;
    void* pool_ = nullptr;
    cudaStream_t compute_stream_ = nullptr;
    cudaStream_t transfer_stream_ = nullptr;
    cudaEvent_t compute_ready_ = nullptr;
    cudaEvent_t transfer_done_ = nullptr;
    std::vector<std::int32_t> owners_;
    std::vector<std::int32_t> free_pages_;
    std::mutex pages_mutex_;
    std::recursive_mutex submission_mutex_;
    // A patch holds both locks when changing this state.
    bool patch_failed_ = false;
};
