#include <torch/csrc/utils/pybind.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include "decode.h"

static void project(const at::Tensor& x, const at::Tensor& w, const at::Tensor& s,
                    const at::Tensor& out, bool matching, bool legacy,
                    const std::optional<at::Tensor>& workspace) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    for (const auto* t : {&x, &w, &s, &out})
        TORCH_CHECK(t->device() == stream.device() && t->is_contiguous() &&
                    uintptr_t(t->data_ptr()) % 16 == 0, "Expected aligned CUDA buffers");
    auto n = x.size(-1), rows = out.size(-1);
    TORCH_CHECK(n > 0 && n <= 32768 && n % 64 == 0 && rows > 0 && rows <= 65536 &&
                x.scalar_type() == at::kHalf && s.scalar_type() == at::kHalf &&
                out.scalar_type() == at::kHalf && w.scalar_type() == at::kByte &&
                w.numel() == rows*n/2 && s.numel() == rows*n/64 &&
                !out.is_alias_of(x) && !out.is_alias_of(s) && !out.is_alias_of(w),
                "Invalid group-64 projection");
    int m = x.numel()/n;
    TORCH_CHECK(m >= 1 && m <= 4 && x.numel() == m*n && out.numel() == m*rows,
                "Invalid W4A16 batch");
    auto src=x.data_ptr();
    if (m==4 && !legacy && n%128==0 && rows%16==0) {
        if (workspace) {
            auto& tmp=*workspace;
            TORCH_CHECK(tmp.device()==x.device() && tmp.is_contiguous() &&
                        tmp.scalar_type()==at::kHalf && tmp.numel()>=x.numel() &&
                        uintptr_t(tmp.data_ptr())%16==0 && !tmp.is_alias_of(x) &&
                        !tmp.is_alias_of(out) && !tmp.is_alias_of(w) && !tmp.is_alias_of(s),
                        "Invalid M=4 workspace");
            prepare_four(src,tmp.data_ptr(),n,stream.stream());
            src=tmp.data_ptr();
        } else {
            legacy=true;
        }
    }
    launch(src,w.data_ptr(),s.data_ptr(),out.data_ptr(),m,n,rows,stream.stream(),matching,legacy);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#include "../../gaia_spec/draft.h"

void bind_decode(py::module_&);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    bind_decode(m);
    m.def("draft_k_steps_native", &draft_k_steps_native);
    m.def("project", &project, py::arg("x"),py::arg("w"),py::arg("s"),py::arg("out"),
          py::arg("matching")=false,py::arg("legacy")=false,py::arg("workspace")=py::none());
}
