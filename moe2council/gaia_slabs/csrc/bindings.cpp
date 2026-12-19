#include "arena.h"
#include <ATen/ops/from_blob.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <numeric>
#include <pybind11/stl.h>

using at::Tensor;

static Tensor pinned(int layers, int heads, int capacity, bool mapped) {
    TORCH_CHECK(layers > 0 && layers <= 36 && heads > 0 && heads <= 8 &&
                capacity > 0 && capacity <= 32768, "Invalid HND chart size");
    void* data;
    // Avoid power-of-two rounding of multi-GiB host charts.
    C10_CUDA_CHECK(cudaHostAlloc(&data, int64_t(layers)*2*heads*capacity*128*2,
                                 mapped ? cudaHostAllocMapped : cudaHostAllocDefault));
    return at::from_blob(data, {layers, 2, heads, capacity, 128},
        [](void* p) { cudaFreeHost(p); }, at::TensorOptions().dtype(at::kHalf));
}

static void check_chart(const Tensor& t) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == at::kHalf &&
        t.is_contiguous() && t.is_pinned() && t.dim() == 5 && t.size(1) == 2 &&
        t.size(4) == 128 && t.size(0) > 0 && t.size(0) <= 36 &&
        t.size(2) > 0 && t.size(2) <= 8 && t.size(3) > 0 && t.size(3) <= 32768,
        "Expected pinned contiguous FP16 [L,2,H,N,128]");
}

static Tensor device_view(Tensor host) {
    check_chart(host);
    void* data;
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&data, host.data_ptr(), 0));
    return at::from_blob(data, host.sizes(), [host](void*) {},
        at::TensorOptions().device(c10::cuda::getCurrentCUDAStream().device()).dtype(at::kHalf));
}

static void gather(Tensor chart, Tensor spot, Tensor ids, Tensor resident) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    for (auto& t : {chart,spot,ids,resident})
        TORCH_CHECK(t.device()==stream.device() && t.is_contiguous() &&
                    uintptr_t(t.data_ptr())%16==0, "Expected aligned CUDA buffers");
    TORCH_CHECK(ids.dim()==3 && ids.sizes()==resident.sizes() &&
                ids.size(2)>0 && ids.size(2)<=32768, "Invalid page table");
    for (auto& t : {chart,spot})
        TORCH_CHECK(t.scalar_type()==at::kHalf && t.dim()==5 && t.size(0)==ids.size(0) &&
                    t.size(0)>0 && t.size(0)<=36 && t.size(1)==2 && t.size(2)==ids.size(1) &&
                    t.size(2)>0 && t.size(2)<=8 && t.size(3)>0 && t.size(3)<=32768 &&
                    t.size(4)==128, "Invalid HND tensor");
    TORCH_CHECK(spot.size(3)%ids.size(2)==0 && !spot.is_alias_of(chart) &&
                !spot.is_alias_of(ids) && !spot.is_alias_of(resident), "Invalid page geometry");
    fetch_pages(chart.data_ptr(), spot.data_ptr(), ids.data_ptr<int>(), resident.data_ptr<int>(),
                ids.numel(), ids.size(1), chart.size(3), ids.size(2), spot.size(3)/ids.size(2),
                stream.stream());
}

// Pool metadata is serialized by the Python GIL. Views share the allocation
// lifetime. Release/remap invalidates the logical binding of old borrowed views.
class StaticSlabAllocator {
    c10::cuda::CUDAStream stream = c10::cuda::getCurrentCUDAStream();
    std::shared_ptr<Arena> arena;
    Tensor storage, in_flight;
    std::vector<std::pair<int,int>> free_list;
    std::vector<int> mapping;
    int virgin = 0;
    void check() const {
        TORCH_CHECK(c10::cuda::getCurrentCUDAStream() == stream, "Wrong compute stream");
    }
    int physical(int id) const {
        check();
        TORCH_CHECK(id >= 0 && id < int(mapping.size()) && mapping[id] >= 0, "Inactive slab");
        return mapping[id];
    }
public:
    StaticSlabAllocator(int64_t bytes, int slab_bytes) {
        TORCH_CHECK(bytes > 0 && bytes <= (int64_t(9)<<29) && slab_bytes >= 256 &&
                    slab_bytes % 256 == 0 && bytes % slab_bytes == 0, "Invalid arena geometry");
        int n = int(bytes / slab_bytes);
        mapping.assign(n, -1);
        free_list.reserve(n);
        arena = std::make_shared<Arena>(bytes, stream.stream());
        storage = at::from_blob(arena->base, {n, slab_bytes/2}, [owner=arena](void*) {},
            at::TensorOptions().device(stream.device()).dtype(at::kHalf));
    }
    ~StaticSlabAllocator() {
        if (in_flight.defined()) cudaStreamSynchronize(arena->transfer_stream_);
    }
    int acquire() {
        check();
        if (free_list.empty()) {
            TORCH_CHECK(virgin < int(mapping.size()), "Slab pool exhausted");
            mapping[virgin] = virgin;
            return virgin++;
        }
        auto [id, slot] = free_list.back();
        free_list.pop_back();
        mapping[id] = slot;
        return id;
    }
    void release(int id) {
        int slot = physical(id);
        // After a swap the released logical and physical ids may differ.
        mapping[id] = -1;
        free_list.emplace_back(id, slot);
    }
    Tensor reserve(int count) {
        check();
        TORCH_CHECK(count > 0 && count <= int(mapping.size())-virgin, "No contiguous zone left");
        int start = virgin;
        std::iota(mapping.begin()+start, mapping.begin()+start+count, start);
        virgin += count;
        return storage.narrow(0, start, count);
    }
    void swap(int a, int b) {
        physical(a);
        physical(b);
        std::swap(mapping[a], mapping[b]);
    }
    Tensor view(int id) { return storage.select(0, physical(id)); }

    void upload(Tensor dst, Tensor src) {
        check();
        TORCH_CHECK(dst.is_alias_of(storage) && dst.is_contiguous() &&
            dst.scalar_type() == at::kHalf && src.device().is_cpu() &&
            src.scalar_type() == at::kHalf && src.is_pinned() && src.is_contiguous() &&
            dst.sizes() == src.sizes() && src.numel() > 0, "Invalid bulk transfer");
        if (in_flight.defined() && !src.is_alias_of(in_flight))
            C10_CUDA_CHECK(cudaEventSynchronize(arena->uploaded));
        arena->upload(dst.data_ptr(), src.data_ptr(), src.nbytes());
        in_flight = src;
    }

    uintptr_t transfer_stream() const {
        check();
        return reinterpret_cast<uintptr_t>(arena->transfer_stream_);
    }
    void patch(Tensor dst, Tensor staged) {
        check();
        TORCH_CHECK(dst.sizes() == staged.sizes() && dst.dim() == 3 && dst.size(0) == 2 &&
                    dst.numel() > 0 && dst.nbytes() <= (1LL<<28) && !dst.is_alias_of(staged),
                    "Invalid residual staging geometry");
        for (auto& t : {dst, staged}) {
            TORCH_CHECK(t.device() == storage.device() && t.scalar_type() == at::kHalf &&
                        t.is_contiguous() && !t.is_alias_of(storage), "Invalid residual buffer");
        }
        arena->patch(dst.data_ptr(), staged.data_ptr(), dst.nbytes());
    }
    void offload(Tensor host, int layer, int offset, Tensor k, Tensor v) {
        check();
        check_chart(host);
        TORCH_CHECK(layer >= 0 && layer < host.size(0) && offset >= 0 &&
            k.dim() == 3 && k.size(0) == host.size(2) && k.size(1) > 0 &&
            k.size(1) <= host.size(3)-offset && k.size(2) == 128 &&
            k.sizes() == v.sizes(), "Invalid append");
        for (auto& src : {k, v}) {
            TORCH_CHECK(src.device() == storage.device() && src.scalar_type() == at::kHalf &&
                        src.is_contiguous(), "Expected contiguous FP16 HND");
        }
        auto dst = static_cast<uint16_t*>(host.data_ptr()) + layer*host.stride(0) + offset*128;
        arena->offload(dst, k.data_ptr(), host.size(3), k.size(1), k.size(0));
        arena->offload(dst + host.stride(1), v.data_ptr(), host.size(3), k.size(1), k.size(0));
    }
};

static int focus(Tensor chart, Tensor index, Tensor probes, Tensor rope, int first, int stop) {
    check_chart(chart);
    int l = chart.size(0), h = chart.size(2), n = chart.size(3);
    for (auto& t : {index, probes, rope})
        TORCH_CHECK(t.device().is_cpu() && t.is_contiguous(), "Expected contiguous CPU tensors");
    TORCH_CHECK(first >= 0 && first < stop && stop <= n &&
        index.scalar_type() == at::kByte && index.sizes() == at::IntArrayRef({l,h,n,32}) &&
        probes.scalar_type() == at::kFloat && probes.dim() == 3 && probes.size(0) <= 64 &&
        probes.size(1) == h && probes.size(2) == 128 && rope.scalar_type() == at::kFloat &&
        rope.sizes() == at::IntArrayRef({n,128}) && !index.is_alias_of(chart) &&
        !index.is_alias_of(probes) && !index.is_alias_of(rope), "Invalid probe tensors");
    py::gil_scoped_release unlock;
    return find_focus(static_cast<uint16_t*>(chart.data_ptr()), index.data_ptr<uint8_t>(),
                      probes.data_ptr<float>(), rope.data_ptr<float>(), h,n,first,stop,probes.size(0));
}

static int score(Tensor chart, Tensor index, Tensor q, Tensor stage, Tensor ids,
                  int indexed, int length, int first, int stop, int page, int threads, int focus,
                 std::vector<Tensor> delta, int stride, int pins, int retained, bool mapped) {
    check_chart(chart);
    check_chart(stage);
    int l = chart.size(0), h = chart.size(2), n = chart.size(3);
    TORCH_CHECK(focus >= -1 && focus < n && 0 <= indexed && indexed <= length && length <= n && first >= 0 &&
        stop <= length && first < stop && page > 0 && (stop-first)%page == 0 &&
        threads > 0 && threads <= 64 && stage.size(0) == l && stage.size(2) == h &&
        stage.size(3)%page == 0 && stage.size(3) <= stop-first, "Invalid scan interval");
    int k = stage.size(3)/page;
    for (auto& t : {index, q, ids})
        TORCH_CHECK(t.device().is_cpu() && t.is_contiguous(), "Host tensors required");
    TORCH_CHECK(index.scalar_type() == at::kByte && index.sizes() == at::IntArrayRef({l,h,n,32}) &&
        ids.scalar_type() == at::kInt && ids.sizes() == at::IntArrayRef({l,h,k}) &&
        q.scalar_type() == at::kFloat && q.dim() == 4 && q.size(0) == l && q.size(1) == h &&
        q.size(2) >= 1 && q.size(2) <= 256 && q.size(3) == 128, "Invalid index/query/output");
    float* ema = nullptr;
    const int* resident = nullptr;
    int64_t* slots = nullptr;
    std::vector<Tensor> args = {chart,index,q,stage,ids};
    if (!delta.empty()) {
        TORCH_CHECK(delta.size() == 3 && stride >= k && stride <= 32768 &&
                    retained >= 0 && retained <= pins && pins <= k, "Invalid delta geometry");
        for (auto& t : delta) {
            TORCH_CHECK(t.device().is_cpu() && t.is_contiguous(), "Host metadata required");
            args.push_back(t);
        }
        TORCH_CHECK(delta[0].sizes() == q.sizes().slice(0,3) &&
                    delta[1].sizes() == ids.sizes() && delta[2].numel() == 2*l*h*k,
                    "Invalid cache metadata");
        ema = delta[0].data_ptr<float>();
        resident = delta[1].data_ptr<int>();
        slots = delta[2].data_ptr<int64_t>();
    } else {
        TORCH_CHECK(!pins && !retained, "Pins require residency metadata");
    }
    for (size_t i=0; i<args.size(); ++i)
        for (size_t j=0; j<i; ++j) TORCH_CHECK(!args[i].is_alias_of(args[j]), "Aliased scan buffers");
    py::gil_scoped_release unlock;
    return scan(static_cast<uint16_t*>(chart.data_ptr()), index.data_ptr<uint8_t>(), q.data_ptr<float>(),
         mapped ? nullptr : static_cast<uint16_t*>(stage.data_ptr()), ids.data_ptr<int>(), l,h,n,indexed,length,
         first,stop,page,k,q.size(2),threads,focus,ema,resident,slots,stride,pins,retained);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_range", [](Tensor chart, Tensor index, int start, int stop) {
        check_chart(chart);
        int l=chart.size(0), h=chart.size(2), n=chart.size(3);
        TORCH_CHECK(index.device().is_cpu() && index.is_contiguous() &&
                    index.scalar_type()==at::kByte && index.sizes()==at::IntArrayRef({l,h,n,32}) &&
                    !index.is_alias_of(chart) && 0<=start && start<stop && stop<=n,
                    "Invalid prefill index range");
        py::gil_scoped_release unlock;
        pack_range(static_cast<uint16_t*>(chart.data_ptr()), index.data_ptr<uint8_t>(),
                   l,h,n,start,stop);
    });
    m.def("page_table", [](Tensor inbox, Tensor current, bool publish) {
        auto stream = c10::cuda::getCurrentCUDAStream();
        TORCH_CHECK(inbox.device()==stream.device() && current.device()==stream.device() &&
                    inbox.is_contiguous() && current.is_contiguous() &&
                    !inbox.is_alias_of(current) && current.numel()>0 && current.numel()<=36*8*32768 &&
                    inbox.numel()==current.numel()+1, "Invalid page table inbox");
        page_table(inbox.data_ptr<int>(), current.data_ptr<int>(), current.numel(),
                   publish, stream.stream());
    });
    py::class_<StaticSlabAllocator>(m, "StaticSlabAllocator")
        .def(py::init<int64_t,int>(), py::arg("bytes")=1LL<<30, py::arg("slab_bytes")=4096)
        .def("acquire", &StaticSlabAllocator::acquire)
        .def("release", &StaticSlabAllocator::release)
        .def("swap", &StaticSlabAllocator::swap)
        .def("view", &StaticSlabAllocator::view)
        .def("reserve", &StaticSlabAllocator::reserve)
        .def("upload", &StaticSlabAllocator::upload)
        .def("transfer_stream", &StaticSlabAllocator::transfer_stream)
        .def("patch", &StaticSlabAllocator::patch)
        .def("offload", &StaticSlabAllocator::offload);
    m.def("pinned", &pinned, py::arg("layers"), py::arg("heads"), py::arg("capacity"),
          py::arg("mapped")=false);
    m.def("device_view", &device_view);
    m.def("gather", &gather);
    m.def("score", &score, py::arg("chart"), py::arg("index"), py::arg("q"),
          py::arg("stage"), py::arg("ids"), py::arg("indexed"), py::arg("length"),
          py::arg("first"), py::arg("stop"), py::arg("page"), py::arg("threads"),
          py::arg("focus"), py::arg("delta")=std::vector<Tensor>{}, py::arg("stride")=0,
          py::arg("pins")=0, py::arg("retained")=0, py::arg("mapped")=false);
    m.def("focus", &focus);
}
