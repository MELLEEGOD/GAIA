#include "slab_allocator.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/types.h>

#include <memory>

void bind_ring_pages(py::module_& module);
void kv_host_quantize_cuda(at::Tensor bank, at::Tensor packed, int64_t length);
void kv_host_restore_cuda(at::Tensor packed, at::Tensor bank, int64_t length);

namespace {
struct PythonSlabAllocator {
    explicit PythonSlabAllocator(std::size_t page_bytes)
        : lifetime_stream(c10::cuda::getStreamFromPool()), slab(page_bytes) {}

    // PyTorch may record an event here when the staging tensor is freed,
    // including after the slab has destroyed its private streams.
    const c10::cuda::CUDAStream lifetime_stream;
    torch::Tensor failed_staging;
    StaticSlabAllocator slab;
};

using Allocator = std::shared_ptr<PythonSlabAllocator>;

class ComputeEvent {
public:
    ComputeEvent(Allocator owner, bool timing) : owner_(std::move(owner)), timing_(timing) {}
    ~ComputeEvent() noexcept {
        if (!event_) return;
        try {
            const c10::cuda::CUDAGuard guard(owner_->slab.device());
            C10_CUDA_CHECK_WARN(cudaEventDestroy(event_));
        } catch (...) {}
    }

    void record() {
        auto submission = owner_->slab.lock_compute_stream();
        std::lock_guard<std::mutex> lock(mutex_);
        const c10::cuda::CUDAGuard guard(owner_->slab.device());
        if (!event_) C10_CUDA_CHECK(cudaEventCreateWithFlags(
            &event_, timing_ ? cudaEventDefault : cudaEventDisableTiming));
        C10_CUDA_CHECK(cudaEventRecord(event_, owner_->slab.compute_stream()));
    }

    bool query() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!event_) return true;
        const auto status = cudaEventQuery(event_);
        if (status == cudaErrorNotReady) {
            cudaGetLastError();
            return false;
        }
        C10_CUDA_CHECK(status);
        return true;
    }

    void synchronize() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (event_) C10_CUDA_CHECK(cudaEventSynchronize(event_));
    }

    float elapsed_time(ComputeEvent& other) {
        if (this == &other) {
            std::lock_guard<std::mutex> lock(mutex_);
            return elapsed_unlocked(other);
        }
        std::scoped_lock lock(mutex_, other.mutex_);
        return elapsed_unlocked(other);
    }

private:
    float elapsed_unlocked(const ComputeEvent& other) const {
        TORCH_CHECK(event_ && other.event_ && timing_ && other.timing_,
                    "Both timing events must be recorded before measuring elapsed time");
        TORCH_CHECK(owner_->slab.device() == other.owner_->slab.device(), "Event devices must match");
        const c10::cuda::CUDAGuard guard(owner_->slab.device());
        float milliseconds;
        C10_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, event_, other.event_));
        return milliseconds;
    }

    Allocator owner_;
    const bool timing_;
    cudaEvent_t event_ = nullptr;
    std::mutex mutex_;
};

py::tuple acquire_slab(const Allocator& owner, std::int32_t ring_id) {
    auto& slab = owner->slab;
    void* page;
    {
        py::gil_scoped_release release;
        page = slab.acquire_slab(ring_id);
    }
    const auto page_id = slab.page_id(page);
    try {
        const auto options = torch::TensorOptions().dtype(torch::kFloat16)
            .device(torch::kCUDA, slab.device());
        auto view = torch::from_blob(page,
            {static_cast<std::int64_t>(slab.page_bytes() / StaticSlabAllocator::fp16_bytes)},
            [owner](void*) {}, options);
        return py::make_tuple(page_id, std::move(view));
    } catch (...) {
        py::gil_scoped_release release;
        slab.release_slab(page_id);
        throw;
    }
}

void hot_patch(PythonSlabAllocator& owner, std::int32_t page_id, const torch::Tensor& staging,
               std::optional<std::size_t> copy_bytes, std::optional<std::int32_t> expected_ring_id) {
    auto& slab = owner.slab;
    TORCH_CHECK(staging.is_cuda() && staging.get_device() == slab.device() &&
                staging.layout() == torch::kStrided && staging.is_contiguous() &&
                staging.scalar_type() == torch::kFloat16 && !staging.requires_grad(),
                "Use a contiguous same-device CUDA FP16 staging tensor without gradients");
    const auto& storage = staging.storage().data_ptr();
    const auto allocator = c10::cuda::CUDACachingAllocator::get();
    const auto deleter = allocator->raw_deleter();
    TORCH_CHECK(allocator->name() == "native" && deleter && storage.get_deleter() == deleter,
                "Staging storage must be owned by PyTorch's native CUDA caching allocator");
    const auto bytes = copy_bytes.value_or(staging.nbytes());
    TORCH_CHECK(bytes <= staging.nbytes(), "Hot patch exceeds staging tensor size");

    const auto producer = c10::cuda::getCurrentCUDAStream(slab.device());
    auto lock = slab.lock_compute_stream();
    c10::cuda::CUDACachingAllocator::recordStream(storage, owner.lifetime_stream);
    owner.failed_staging = staging;
    try {
        slab.atomic_hot_patch_slab(page_id, staging.data_ptr(), bytes,
                                   producer.stream(), owner.lifetime_stream.stream(), expected_ring_id);
    } catch (...) {
        if (!slab.patch_failed()) owner.failed_staging.reset();
        throw;
    }
    owner.failed_staging.reset();
}

class ComputeStreamContext {
public:
    explicit ComputeStreamContext(Allocator owner) : owner_(std::move(owner)) {}

    void enter() {
        {
            py::gil_scoped_release release;
            lock_ = owner_->slab.lock_compute_stream();
        }
        stream_guard_.emplace(c10::cuda::getStreamFromExternal(
            owner_->slab.compute_stream(), owner_->slab.device()));
    }

    void exit(py::args) {
        stream_guard_.reset();
        if (lock_.owns_lock()) {
            lock_.unlock();
        }
    }

private:
    Allocator owner_;
    std::unique_lock<std::recursive_mutex> lock_;
    std::optional<c10::cuda::CUDAStreamGuard> stream_guard_;
};

py::object run_on_compute_stream(PythonSlabAllocator& owner, const py::function& submit) {
    auto lock = [&owner] {
        py::gil_scoped_release release;
        return owner.slab.lock_compute_stream();
    }();
    const c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromExternal(
        owner.slab.compute_stream(), owner.slab.device()));
    return submit();
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    bind_ring_pages(module);
    module.def("kv_host_quantize", &kv_host_quantize_cuda);
    module.def("kv_host_restore", &kv_host_restore_cuda);
    py::class_<ComputeEvent, std::shared_ptr<ComputeEvent>>(module, "ComputeEvent")
        .def("record", &ComputeEvent::record, py::call_guard<py::gil_scoped_release>())
        .def("query", &ComputeEvent::query, py::call_guard<py::gil_scoped_release>())
        .def("synchronize", &ComputeEvent::synchronize, py::call_guard<py::gil_scoped_release>())
        .def("elapsed_time", &ComputeEvent::elapsed_time, py::arg("other"),
             py::call_guard<py::gil_scoped_release>());
    py::class_<ComputeStreamContext>(module, "ComputeStreamContext")
        .def("__enter__", [](ComputeStreamContext& self) -> ComputeStreamContext& {
            self.enter();
            return self;
        })
        .def("__exit__", &ComputeStreamContext::exit);

    py::class_<PythonSlabAllocator, Allocator>(module, "StaticSlabAllocator")
        .def(py::init<std::size_t>(), py::arg("page_bytes"))
        .def_property_readonly("pool_bytes", [](const PythonSlabAllocator&) {
            return StaticSlabAllocator::pool_bytes;
        })
        .def_property_readonly("page_bytes", [](const PythonSlabAllocator& owner) {
            return owner.slab.page_bytes();
        })
        .def_property_readonly("page_count", [](const PythonSlabAllocator& owner) {
            return owner.slab.page_count();
        })
        .def("acquire_slab", &acquire_slab, py::arg("ring_id"),
             "Return (page_id, zero-copy FP16 view) cleared in compute-stream order.")
        .def("release_slab", [](PythonSlabAllocator& owner, std::int32_t page_id) {
            owner.slab.release_slab(page_id);
        }, py::arg("page_id"), py::call_guard<py::gil_scoped_release>(),
             "Queue a page clear after its final submission and recycle the lease.")
        .def("write_scalar", [](PythonSlabAllocator& owner, std::int32_t page_id, std::int64_t offset,
                                 double value, std::optional<std::int32_t> expected_ring_id) {
            owner.slab.write_scalar(page_id, offset, value, expected_ring_id);
        }, py::arg("page_id"), py::arg("offset"), py::arg("value"), py::arg("expected_ring_id") = py::none(),
             py::call_guard<py::gil_scoped_release>(), "Queue one checked FP16 scalar write on the compute stream.")
        .def("matvec", [](PythonSlabAllocator& owner, std::int32_t page_id, torch::Tensor input,
                           torch::Tensor output, std::optional<std::int32_t> expected_ring_id) {
            TORCH_CHECK(input.is_cuda() && output.is_cuda() && input.get_device() == owner.slab.device() &&
                        output.device() == input.device() && input.scalar_type() == torch::kFloat16 &&
                        output.scalar_type() == torch::kFloat16 && input.dim() == 1 && output.dim() == 1 &&
                        input.is_contiguous() && output.is_contiguous() && !input.requires_grad() &&
                        !output.requires_grad(), "Use contiguous same-device FP16 inference vectors");
            const auto rows = output.numel(), width = input.numel();
            TORCH_CHECK(rows > 0 && width > 0 && rows <= owner.slab.page_bytes() / 2 / width,
                        "Projection dimensions must fit the slab page");
            const auto stream = c10::cuda::getStreamFromExternal(owner.slab.compute_stream(), owner.slab.device());
            TORCH_CHECK(c10::cuda::getCurrentCUDAStream(owner.slab.device()).stream() == stream.stream(),
                        "Submit projections inside the allocator compute stream context");
            auto lock = owner.slab.lock_compute_stream();
            auto* source = owner.slab.checked_slab(page_id, expected_ring_id);
            const auto overlap = [](std::uintptr_t a, std::size_t an, std::uintptr_t b, std::size_t bn) {
                return a <= b ? b - a < an : a - b < bn;
            };
            const auto out = reinterpret_cast<std::uintptr_t>(output.data_ptr());
            TORCH_CHECK(!overlap(out, rows * 2, reinterpret_cast<std::uintptr_t>(source), rows * width * 2) &&
                        !overlap(out, rows * 2, reinterpret_cast<std::uintptr_t>(input.data_ptr()), width * 2),
                        "Projection output must not overlap its weights or input");
            const c10::cuda::CUDAGuard guard(owner.slab.device());
            c10::cuda::CUDACachingAllocator::recordStream(input.storage().data_ptr(), stream);
            c10::cuda::CUDACachingAllocator::recordStream(output.storage().data_ptr(), stream);
            const auto weight = torch::from_blob(source, {rows, width}, input.options());
            at::mv_out(output, weight, input);
        }, py::arg("page_id"), py::arg("input"), py::arg("output"), py::arg("expected_ring_id") = py::none(),
             py::call_guard<py::gil_scoped_release>(), "Project a live FP16 slab matrix into a caller-owned output vector.")
        .def("atomic_hot_patch_slab", &hot_patch, py::arg("target_page_id"),
             py::arg("staging"), py::arg("copy_bytes") = py::none(),
             py::arg("expected_ring_id") = py::none(),
             py::call_guard<py::gil_scoped_release>(),
             "Queue a prefix copy from a CUDA staging tensor produced on the current PyTorch stream.")
        .def("compute_stream_context", [](const Allocator& owner) {
            return std::make_unique<ComputeStreamContext>(owner);
        }, "Context manager acquiring the compute stream lock and CUDA stream guard.")
        .def("run_on_compute_stream", &run_on_compute_stream, py::arg("submit"),
             "Submit all slab accesses in this callback. Order other streams with normal PyTorch events.")
        .def("event", [](const Allocator& owner, bool timing) {
            return std::make_shared<ComputeEvent>(owner, timing);
        }, py::arg("enable_timing") = false,
             "Create a completion event bound to this allocator's compute stream; record/query/synchronize/elapsed_time.");
}
