#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <algorithm>

__global__ void write_slab_scalar_kernel(__half* target, float value) {
    *target = __float2half_rn(value);
}

void write_slab_scalar_cuda(void* target, float value, cudaStream_t stream) {
    write_slab_scalar_kernel<<<1, 1, 0, stream>>>(static_cast<__half*>(target), value);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Prototype GEMM: inputs and active weights are read directly from their pointers.
// shortcut: scalar dot products favor clarity; use tiled GEMM for production throughput.
template<typename T> __device__ float as_float(T value) { return value; }
template<> __device__ float as_float(__half value) { return __half2float(value); }
template<typename T> __device__ T as_storage(float value) { return value; }
template<> __device__ __half as_storage(float value) { return __float2half_rn(value); }

// FP16 inputs/weights stay FP16; float accumulation lives only in registers.
template<typename T>
__global__ void ring_fast_path_cuda_kernel(const T* hidden, const T* weight,
                                          T* output, int64_t tokens,
                                          int64_t out, int64_t in) {
    for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < tokens * out; index += int64_t(blockDim.x) * gridDim.x) {
        const int64_t row = index / out, column = index % out;
        float value = 0;
        for (int64_t k = 0; k < in; ++k)
            value += as_float(hidden[row * in + k]) * as_float(weight[column * in + k]);
        output[index] = as_storage<T>(value);
    }
}

at::Tensor ring_forward_cuda(at::Tensor hidden, at::Tensor weight) {
    TORCH_CHECK(hidden.is_cuda() && hidden.device() == weight.device()
        && hidden.scalar_type() == weight.scalar_type()
        && (hidden.scalar_type() == at::kFloat || hidden.scalar_type() == at::kHalf) && hidden.is_contiguous()
        && hidden.dim() == 2 && hidden.size(0) > 0 && hidden.size(1) == weight.size(1)
        && !hidden.requires_grad(), "Invalid inference hidden states");
    auto output = at::empty({hidden.size(0), weight.size(0)}, hidden.options());
    auto blocks = std::min<int64_t>((output.numel() + 255) / 256, 65535);
    auto stream = c10::cuda::getCurrentCUDAStream(hidden.get_device()).stream();
    if (hidden.scalar_type() == at::kHalf) {
        ring_fast_path_cuda_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(hidden.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
            hidden.size(0), weight.size(0), weight.size(1));
    } else {
        ring_fast_path_cuda_kernel<<<blocks, 256, 0, stream>>>(
            hidden.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
            hidden.size(0), weight.size(0), weight.size(1));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

// One fused K/V append reads Qwen's original strided [1, heads, tokens, dim]
// tensors. No transpose/contiguous packing tensors or dtype conversions.
template<typename T>
__global__ void ring_kv_append_kernel(const T* key, const T* value, T* key_bank, T* value_bank,
    int64_t heads, int64_t tokens, int64_t dim, int64_t capacity, int64_t start,
    int64_t kh, int64_t kt, int64_t kd, int64_t vh, int64_t vt, int64_t vd) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < heads * tokens * dim; i += int64_t(blockDim.x) * gridDim.x) {
        const auto d = i % dim, t = (i / dim) % tokens, h = i / (tokens * dim);
        const auto dst = (h * capacity + start + t) * dim + d;
        key_bank[dst] = key[h * kh + t * kt + d * kd];
        value_bank[dst] = value[h * vh + t * vt + d * vd];
    }
}

void ring_kv_append_cuda(at::Tensor key, at::Tensor value,
                         at::Tensor key_bank, at::Tensor value_bank, int64_t start) {
    auto stream = c10::cuda::getCurrentCUDAStream(key.get_device()).stream();
    const int64_t blocks = std::min<int64_t>((key.numel() + 255) / 256, 65535);
    if (key.scalar_type() == at::kHalf) {
        ring_kv_append_kernel<<<blocks, 256, 0, stream>>>(key.data_ptr<at::Half>(), value.data_ptr<at::Half>(),
            key_bank.data_ptr<at::Half>(), value_bank.data_ptr<at::Half>(),
            key.size(1), key.size(2), key.size(3), key_bank.size(1), start,
            key.stride(1), key.stride(2), key.stride(3), value.stride(1), value.stride(2), value.stride(3));
    } else {
        ring_kv_append_kernel<<<blocks, 256, 0, stream>>>(key.data_ptr<float>(), value.data_ptr<float>(),
            key_bank.data_ptr<float>(), value_bank.data_ptr<float>(),
            key.size(1), key.size(2), key.size(3), key_bank.size(1), start,
            key.stride(1), key.stride(2), key.stride(3), value.stride(1), value.stride(2), value.stride(3));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
