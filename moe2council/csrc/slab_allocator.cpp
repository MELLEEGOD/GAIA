// One allocator-owned CUDA slab. Borrowed page views share its storage lifetime.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <mutex>
#include <shared_mutex>
#include <array>
#include <vector>
#include <tuple>
#include <algorithm>

torch::Tensor ring_forward_cuda(torch::Tensor hidden, torch::Tensor weight);
void ring_kv_append_cuda(torch::Tensor key, torch::Tensor value,
                         torch::Tensor key_bank, torch::Tensor value_bank, int64_t start);

class PageManager {
    torch::Tensor slab;
    c10::cuda::CUDAStream stream;
    int64_t active = 0;
    mutable std::shared_mutex mutex;

    void check(int64_t page) const {
        TORCH_CHECK(page >= 0 && page < slab.size(0), "Page index out of bounds");
        TORCH_CHECK(c10::cuda::getCurrentCUDAStream(slab.get_device()) == stream,
                    "Use the construction CUDA stream");
    }
public:
    PageManager(int64_t pages, int64_t out, int64_t in, bool half = false)
        : stream(c10::cuda::getCurrentCUDAStream()) {
        TORCH_CHECK(pages > 0 && out > 0 && in > 0, "Positive slab dimensions required");
        slab = torch::zeros({pages, out, in},
                           torch::TensorOptions().device(torch::kCUDA).dtype(half ? torch::kFloat16 : torch::kFloat32));
    }
    void activate(int64_t page) {
        std::unique_lock<std::shared_mutex> lock(mutex);
        check(page);
        active = page;  // Pointer selection only; no tensor transfer or allocation.
    }
    torch::Tensor view(int64_t page) const {
        std::shared_lock<std::shared_mutex> lock(mutex);
        check(page);
        return slab.select(0, page);
    }
    uintptr_t pointer(int64_t page) const { return reinterpret_cast<uintptr_t>(view(page).data_ptr()); }
    torch::Tensor storage() const {
        std::shared_lock<std::shared_mutex> lock(mutex);
        check(0);
        return slab;
    }
    void copy(int64_t page, torch::Tensor source) {
        TORCH_CHECK(source.dim() == 2 && source.size(0) == slab.size(1), "Invalid full-page source");
        write_rows(page, 0, source);
    }
    void write_rows(int64_t page, int64_t offset, torch::Tensor source) {
        std::unique_lock<std::shared_mutex> lock(mutex);
        check(page);
        c10::cuda::CUDAGuard guard(slab.device());
        TORCH_CHECK(source.dim() == 2 && source.size(0) > 0 && source.size(1) == slab.size(2)
                    && offset >= 0 && source.size(0) <= slab.size(1)
                    && offset <= slab.size(1) - source.size(0), "Page write out of bounds");
        auto target = slab.select(0, page).narrow(0, offset, source.size(0));
        TORCH_CHECK(source.device() == slab.device() && source.scalar_type() == slab.scalar_type()
                    && source.is_contiguous()
                    && !source.requires_grad(), "Invalid source weights");
        TORCH_CHECK(!source.is_alias_of(slab), "Source must not alias slab");
        c10::cuda::CUDACachingAllocator::recordStream(source.storage().data_ptr(), stream);
        C10_CUDA_CHECK(cudaMemcpyAsync(target.data_ptr(), source.data_ptr(),
            target.numel() * target.element_size(), cudaMemcpyDeviceToDevice, stream.stream()));
    }
    void zero(int64_t page) {
        std::unique_lock<std::shared_mutex> lock(mutex);
        check(page);
        c10::cuda::CUDAGuard guard(slab.device());
        auto target = slab.select(0, page);
        C10_CUDA_CHECK(cudaMemsetAsync(target.data_ptr(), 0,
            target.numel() * target.element_size(), stream.stream()));
    }
    torch::Tensor forward(torch::Tensor hidden) {
        std::shared_lock<std::shared_mutex> lock(mutex);
        check(active);
        c10::cuda::CUDAGuard guard(slab.device());
        return ring_forward_cuda(hidden, slab.select(0, active));
    }
    torch::Tensor routed_linear(torch::Tensor hidden, c10::optional<torch::Tensor> bias,
                                int64_t position, int64_t page_size) {
        std::unique_lock<std::shared_mutex> lock(mutex);
        check(0);
        TORCH_CHECK(position >= 0 && page_size > 0, "Invalid routing position");
        TORCH_CHECK(hidden.dim() == 3 && hidden.size(0) == 1 && hidden.size(1) > 0
                    && hidden.size(2) == slab.size(2) && hidden.device() == slab.device()
                    && hidden.scalar_type() == slab.scalar_type() && hidden.is_contiguous()
                    && !hidden.requires_grad(), "Invalid routed hidden states");
        if (bias.has_value()) {
            const auto& b = bias.value();
            TORCH_CHECK(b.dim() == 1 && b.size(0) == slab.size(1) && b.device() == slab.device()
                        && b.scalar_type() == slab.scalar_type() && !b.requires_grad(), "Invalid bias");
        }
        c10::cuda::CUDAGuard guard(slab.device());
        active = (position / page_size) % slab.size(0);
        // Same ATen/cuBLAS operator and fused bias as nn.Linear. All regional
        // pages contain identical pretrained weights, including during prefill.
        return at::linear(hidden, slab.select(0, active), bias);
    }
};

class RegionalCache {
    torch::Tensor kv, context, positions;
    c10::cuda::CUDAStream stream;
    std::vector<int64_t> lengths;
    std::vector<std::array<int64_t, 4>> transitions;
    int64_t page_size, regions, active_ring = -1, updates = 0;
    int64_t context_start = 0, projections = 0;
    std::mutex mutex;

    void check() {
        TORCH_CHECK(c10::cuda::getCurrentCUDAStream(kv.get_device()) == stream,
                    "Use the construction CUDA stream");
    }
public:
    using State = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t,
                             std::vector<std::array<int64_t, 4>>>;
    RegionalCache(int64_t layers, int64_t heads, int64_t dim, int64_t hidden,
                  int64_t pages, int64_t page_tokens, int64_t rings, bool half)
        : stream(c10::cuda::getCurrentCUDAStream()), lengths(layers, 0),
          page_size(page_tokens), regions(rings) {
        TORCH_CHECK(layers > 0 && heads > 0 && dim > 0 && hidden > 0
                    && pages > 0 && page_tokens > 0 && rings > 0, "Positive cache dimensions required");
        auto options = torch::TensorOptions().device(torch::kCUDA).dtype(half ? torch::kFloat16 : torch::kFloat32);
        kv = torch::zeros({layers, 2, heads, pages * page_tokens, dim}, options);
        context = torch::zeros({1, pages * page_tokens, hidden}, options);
        positions = torch::arange(pages * page_tokens, options.dtype(torch::kInt64));
    }
    torch::Tensor position_table() { check(); return positions; }
    torch::Tensor context_storage() { check(); return context; }
    torch::Tensor kv_storage() { check(); return kv; }
    torch::Tensor bank(int64_t layer, int64_t kind) {
        check();
        TORCH_CHECK(layer >= 0 && layer < kv.size(0) && (kind == 0 || kind == 1), "Invalid KV bank");
        return kv.select(0, layer).select(0, kind);
    }
    torch::Tensor append_context(torch::Tensor source, int64_t start) {
        std::lock_guard<std::mutex> lock(mutex);
        check();
        TORCH_CHECK(source.dim() == 3 && source.size(0) == 1 && source.size(1) > 0
                    && source.size(2) == context.size(2) && source.is_contiguous()
                    && source.device() == context.device() && source.scalar_type() == context.scalar_type()
                    && !source.requires_grad() && !source.is_alias_of(context), "Invalid context embeddings");
        TORCH_CHECK(start >= 0 && source.size(1) <= context.size(1)
                    && start <= context.size(1) - source.size(1), "Context capacity exceeded");
        context_start = start;
        c10::cuda::CUDAGuard guard(context.device());
        auto target = context.narrow(1, start, source.size(1));
        c10::cuda::CUDACachingAllocator::recordStream(source.storage().data_ptr(), stream);
        C10_CUDA_CHECK(cudaMemcpyAsync(target.data_ptr(), source.data_ptr(),
                       source.numel() * source.element_size(), cudaMemcpyDeviceToDevice, stream.stream()));
        for (int64_t page = start / page_size; page <= (start + source.size(1) - 1) / page_size; ++page) {
            const auto ring = page % regions;
            if (ring != active_ring) {
                transitions.push_back({std::max(start, page * page_size), active_ring, ring, page});
                active_ring = ring;
            }
        }
        return target;
    }
    torch::Tensor project(PageManager& weights, torch::Tensor hidden,
                          c10::optional<torch::Tensor> bias) {
        std::lock_guard<std::mutex> lock(mutex);
        check();
        auto result = weights.routed_linear(hidden, bias, context_start, page_size);
        ++projections;
        return result;
    }
    std::vector<torch::Tensor> update(int64_t layer, torch::Tensor key,
                                     torch::Tensor value, c10::optional<torch::Tensor> position_view) {
        std::lock_guard<std::mutex> lock(mutex);
        check();
        TORCH_CHECK(layer >= 0 && layer < kv.size(0), "Invalid layer");
        const auto start = lengths[layer];
        TORCH_CHECK(key.dim() == 4 && key.size(0) == 1 && key.size(1) == kv.size(2)
                    && key.size(2) > 0 && key.size(3) == kv.size(4) && key.sizes() == value.sizes(), "Invalid KV shape");
        for (const auto& source : {key, value}) {
            TORCH_CHECK(source.device() == kv.device() && source.scalar_type() == kv.scalar_type()
                        && source.layout() == at::kStrided && !source.requires_grad()
                        && !source.is_alias_of(kv), "Invalid KV dtype/device/ownership");
        }
        TORCH_CHECK(key.size(2) <= kv.size(3) && start <= kv.size(3) - key.size(2), "KV capacity exceeded");
        // The trusted positions view comes from the preallocated table. Check
        // pointer/shape metadata, never a GPU scalar or per-layer torch.equal.
        if (position_view.has_value()) {
            const auto& pos = position_view.value();
            TORCH_CHECK(pos.dim() == 1 && pos.numel() == key.size(2)
                        && pos.scalar_type() == torch::kInt64 && pos.device() == kv.device(),
                        "Invalid cache positions");
            // Owned sequential views require metadata only. Foreign public inputs
            // retain value validation, including noncontiguous views.
            TORCH_CHECK((pos.is_contiguous() && pos.data_ptr<int64_t>() == positions.data_ptr<int64_t>() + start)
                        || at::equal(pos, positions.narrow(0, start, key.size(2))),
                        "Use sequential cache positions");
        }
        c10::cuda::CUDAGuard guard(kv.device());
        auto key_bank = bank(layer, 0), value_bank = bank(layer, 1);
        c10::cuda::CUDACachingAllocator::recordStream(key.storage().data_ptr(), stream);
        c10::cuda::CUDACachingAllocator::recordStream(value.storage().data_ptr(), stream);
        ring_kv_append_cuda(key, value, key_bank, value_bank, start);
        lengths[layer] += key.size(2);
        ++updates;
        return {key_bank.narrow(1, 0, lengths[layer]).unsqueeze(0),
                value_bank.narrow(1, 0, lengths[layer]).unsqueeze(0)};
    }
    std::vector<std::array<int64_t, 4>> handoffs() { check(); return transitions; }
    int64_t update_count() { return updates; }
    int64_t projection_count() { return projections; }
    State state() {
        std::lock_guard<std::mutex> lock(mutex);
        check();
        for (const auto length : lengths) TORCH_CHECK(length == lengths[0], "KV layer lengths diverged");
        return {lengths[0], updates, projections, active_ring, context_start, transitions};
    }
    void restore_state(const State& state) {
        std::lock_guard<std::mutex> lock(mutex);
        check();
        const auto length = std::get<0>(state), restored_updates = std::get<1>(state);
        const auto restored_projections = std::get<2>(state), ring = std::get<3>(state), start = std::get<4>(state);
        auto restored_transitions = std::get<5>(state);
        TORCH_CHECK(length >= 0 && length <= kv.size(3) && restored_updates >= 0 && restored_projections >= 0
                    && ring >= -1 && ring < regions && start >= 0
                    && start <= std::max(kv.size(3), regions * page_size), "Invalid KV state metadata");
        for (const auto& transition : restored_transitions) {
            TORCH_CHECK(transition[0] >= 0 && transition[0] < kv.size(3)
                        && transition[1] >= -1 && transition[1] < regions
                        && transition[2] >= 0 && transition[2] < regions
                        && transition[3] == transition[0] / page_size, "Invalid KV state handoff");
        }
        std::fill(lengths.begin(), lengths.end(), length);
        updates = restored_updates;
        projections = restored_projections;
        active_ring = ring;
        context_start = start;
        transitions.swap(restored_transitions);
    }
    void truncate(int64_t length) {
        std::lock_guard<std::mutex> lock(mutex);
        check();
        TORCH_CHECK(length >= 0, "Invalid KV rewind");
        for (const auto current : lengths) TORCH_CHECK(length <= current, "Invalid KV rewind");
        kv.narrow(3, length, kv.size(3) - length).zero_();
        context.narrow(1, length, context.size(1) - length).zero_();
        std::fill(lengths.begin(), lengths.end(), length);
        transitions.erase(std::remove_if(transitions.begin(), transitions.end(),
            [length](const auto& row) { return row[0] >= length; }), transitions.end());
        active_ring = length ? ((length - 1) / page_size) % regions : -1;
        context_start = std::max(int64_t(0), length - 1);
    }
    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        check();
        c10::cuda::CUDAGuard guard(kv.device());
        kv.zero_();
        context.zero_();
        std::fill(lengths.begin(), lengths.end(), 0);
        updates = projections = context_start = 0;
        active_ring = -1;
        transitions.clear();
    }
    // Graph capture freezes addresses/shapes; positions remain device tensors.
    torch::Tensor graph_context(torch::Tensor source, torch::Tensor pos) {
        check();
        TORCH_CHECK(source.dim() == 3 && source.size(0) == 1 && source.size(1) >= 1
                    && source.size(2) == context.size(2) && source.device() == context.device()
                    && source.scalar_type() == context.scalar_type() && !source.requires_grad()
                    && !source.is_alias_of(context) && pos.dim() == 1 && pos.numel() == source.size(1)
                    && pos.device() == context.device() && pos.scalar_type() == at::kLong,
                    "Invalid graph context inputs");
        context.index_copy_(1, pos, source);
        return context.index_select(1, pos);
    }
    std::vector<torch::Tensor> graph_update(int64_t layer, torch::Tensor key,
                                          torch::Tensor value, torch::Tensor pos) {
        check();
        auto k = bank(layer, 0), v = bank(layer, 1);
        TORCH_CHECK(pos.dim() == 1 && pos.numel() >= 1 && pos.device() == kv.device()
                    && pos.scalar_type() == at::kLong, "Invalid graph position");
        TORCH_CHECK(key.sizes() == value.sizes() && key.dim() == 4 && key.size(0) == 1
                    && key.size(1) == kv.size(2) && key.size(2) == pos.numel() && key.size(3) == kv.size(4)
                    && key.scalar_type() == kv.scalar_type() && value.scalar_type() == kv.scalar_type()
                    && key.device() == kv.device() && value.device() == kv.device()
                    && !key.requires_grad() && !value.requires_grad()
                    && !key.is_alias_of(kv) && !value.is_alias_of(kv), "Invalid graph KV states");
        k.index_copy_(1, pos, key.squeeze(0));
        v.index_copy_(1, pos, value.squeeze(0));
        return {k.unsqueeze(0), v.unsqueeze(0)};
    }
    void graph_ring(int64_t ring) {
        check();
        TORCH_CHECK(ring >= 0 && ring < regions, "Invalid graph ring");
        context_start = ring * page_size;
    }
    void graph_restore(int64_t projection_calls) { projections = projection_calls; }
    void graph_commit(int64_t position, int64_t count = 1) {
        check();
        TORCH_CHECK(position == lengths[0] && count >= 1 && count <= kv.size(3) - position, "Invalid graph decode position");
        for (const auto length : lengths) {
            TORCH_CHECK(length == position, "Graph layer lengths diverged");
        }
        for (auto& length : lengths) length += count;
        updates += kv.size(0);
        projections += 2 * kv.size(0);
        const auto page = position / page_size, ring = page % regions;
        if (ring != active_ring) {
            transitions.push_back({position, active_ring, ring, page});
            active_ring = ring;
        }
        context_start = position;
    }
};

void bind_ring_pages(pybind11::module_& m) {
    pybind11::class_<PageManager>(m, "PageManager")
        .def(pybind11::init<int64_t, int64_t, int64_t, bool>(),
             pybind11::arg("pages"), pybind11::arg("out"), pybind11::arg("in"), pybind11::arg("half") = false)
        .def("activate", &PageManager::activate).def("view", &PageManager::view)
        .def("pointer", &PageManager::pointer).def("copy", &PageManager::copy)
        .def("zero", &PageManager::zero).def("forward", &PageManager::forward)
        .def("storage", &PageManager::storage).def("write_rows", &PageManager::write_rows)
        .def("routed_linear", &PageManager::routed_linear);
    pybind11::class_<RegionalCache>(m, "RegionalCache")
        .def(pybind11::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool>())
        .def("position_table", &RegionalCache::position_table)
        .def("context_storage", &RegionalCache::context_storage)
        .def("kv_storage", &RegionalCache::kv_storage)
        .def("bank", &RegionalCache::bank)
        .def("append_context", &RegionalCache::append_context)
        .def("project", &RegionalCache::project)
        .def("update", &RegionalCache::update)
        .def("handoffs", &RegionalCache::handoffs)
        .def("update_count", &RegionalCache::update_count)
        .def("projection_count", &RegionalCache::projection_count)
        .def("graph_context", &RegionalCache::graph_context)
        .def("graph_update", &RegionalCache::graph_update)
        .def("graph_ring", &RegionalCache::graph_ring)
        .def("graph_restore", &RegionalCache::graph_restore)
        .def("graph_commit", &RegionalCache::graph_commit, pybind11::arg("position"), pybind11::arg("count") = 1)
        .def("state", &RegionalCache::state)
        .def("restore_state", &RegionalCache::restore_state)
        .def("truncate", &RegionalCache::truncate)
        .def("clear", &RegionalCache::clear);
}
